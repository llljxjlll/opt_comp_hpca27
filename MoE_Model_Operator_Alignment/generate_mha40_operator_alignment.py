"""MHA-40 surrogate compute alignment; preserve the existing MLA package."""
from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import generate_prefill_trace as base
import generate_moe_operator_alignment as legacy

MODEL=base.DEEPSEEK_MHA40_NAME
B,L,D,H,DH,VOCAB=16,60,5120,40,128,102400
FD,FE,E,K,SHARED=12288,1536,160,6,2
FA=(K+SHARED)*FE
DOMAIN=legacy.DOMAIN


def operators(s):
    m,t=B*s,s*(s+1)//2
    rows=[]
    def add(scope,name,domain,formula,shape,ops,repeat,note=''):
        rows.append(legacy.Op(len(rows)+1,scope,name,'GEMM' if domain!='Vector' else 'Nonlinear/vector',
                              domain,formula,shape,int(ops),repeat,False,note))
    original_ffn=legacy.operators(s)
    for scope,repeat in (('dense_first',1),('moe_per_layer',59)):
        add(scope,'Attention RMSNorm','Vector','6*M*d','[M,d]',6*m*D,repeat)
        add(scope,'Fused QKV projection (MHA-40)','Optical','2*M*d*(3*d) = 6*M*d^2',
            '[M,5120] x [5120,15360]',6*m*D*D,repeat,'Q, K and V each have 40 heads x 128 dimensions.')
        add(scope,'Q/K RoPE (MHA-40)','Vector','3*M*(d+d) = 6*M*d',
            'Q/K: [B,40,S,128]',6*m*D,repeat,'Full 128-d per-head RoPE is the surrogate assumption.')
        add(scope,'Q×Kᵀ (40-head MHA)','Electrical','2*B*H*T*d_h = 2*B*T*d',
            '[B,40,S,128] x [B,40,128,S], causal',2*B*H*t*DH,repeat,'Logical lower triangle; no tile padding.')
        add(scope,'Scale + causal softmax','Vector','10*B*H*T',
            '[B,40,S,S], causal valid positions',10*B*H*t,repeat,'Equivalent vector-op budget, not exact FlashAttention/SFU instructions.')
        add(scope,'Attention probability × V','Optical','2*B*H*T*d_h = 2*B*T*d',
            '[B,40,S,S] x [B,40,S,128], causal',2*B*H*t*DH,repeat,'Same logical operation count as QK for this MHA-40 surrogate.')
        add(scope,'Attention output projection','Optical','2*M*d*d',
            '[M,5120] x [5120,5120]',2*m*D*D,repeat)
        add(scope,'Attention residual add','Vector','M*d','[M,d] + [M,d]',m*D,repeat)
        add(scope,'FFN/MoE RMSNorm','Vector','6*M*d','[M,d]',6*m*D,repeat)
        # FFN parameters and work are identical to the existing MLA model.
        ffn_start=next(op.order for op in original_ffn if op.scope==scope and op.operator=='FFN/MoE RMSNorm')
        for op in original_ffn:
            if op.scope==scope and op.order>ffn_start:
                rows.append(replace(op,order=len(rows)+1))
    for op in original_ffn:
        if op.scope=='once':
            rows.append(replace(op,order=len(rows)+1))
    return rows


def verify(rows,dataset):
    stages={'dense_first':'Dense block 0 ×1','moe_per_layer':'MoE block ×59','once':'Output'}
    source=base.trace_deepseek(dataset,base.DATASETS[dataset],equivalent_mha40=True)
    matched={(r.stage,r.operator):r for r in source if r.domain in base.PEAK}
    assert len(rows)==len(matched)==33
    for op in rows:
        r=matched[(stages[op.scope],op.operator)]
        assert (op.ops,op.repeat,op.domain,op.moe_ffn)==(r.ops_per_repeat,r.repeat,r.domain,r.is_moe_ffn_gemm)
    with (ROOT/'Prefill_Compute_Trace_B16_DS_MHA40.csv').open(encoding='utf-8-sig',newline='') as f:
        saved=[r for r in csv.DictReader(f) if r['dataset']==dataset and r['domain'] in base.PEAK]
    assert len(saved)==33
    for op in rows:
        r=next(r for r in saved if r['stage']==stages[op.scope] and r['operator']==op.operator)
        assert op.ops==round(float(r['ops_per_repeat'])) and op.repeat==int(r['repeat'])
    return matched,stages


def prepare(output_json):
    folder=Path(__file__).resolve().parent
    records,sets=[],{}
    for dataset,s in base.DATASETS.items():
        rows=operators(s)
        source,stages=verify(rows,dataset)
        sets[dataset]=rows
        for op in rows:
            group='Optical-MoE-FFN' if op.moe_ffn else op.domain
            beta_name,beta=base.COMPUTE_BETA[group]
            peak,util=base.PEAK[op.domain],base.UTIL[op.domain]
            time=op.ops/(peak*util)*1e6
            records.append(dict(model=MODEL,dataset=dataset,batch=B,sequence=s,tokens_M=B*s,
                causal_pairs_T=s*(s+1)//2,layers=L,hidden_d=D,heads_H=H,head_dim=DH,ffn_dim=FD,vocab=VOCAB,
                order=op.order,scope=op.scope,operator=op.operator,kind=op.kind,compute_domain=DOMAIN[op.domain],
                formula=op.formula,repeat=op.repeat,ops_per_invocation=op.ops,GOp_per_invocation=op.ops/1e9,
                total_ops=op.ops*op.repeat,total_GOp=op.ops*op.repeat/1e9,compute_beta_name=beta_name,compute_beta=beta,
                base_compute_time_per_invocation_us=time,base_compute_total_time_us=time*op.repeat,
                ideal_time_per_invocation_us=beta*time,ideal_total_time_us=beta*time*op.repeat,note=op.note,
                shape=op.shape,block_type='dense' if op.scope=='dense_first' else 'moe' if op.scope=='moe_per_layer' else 'output',
                dense_ffn_dim=FD,expert_ffn_dim=FE,routed_experts=E,routed_top_k=K,shared_experts=SHARED,
                active_ffn_width=FA,is_moe_ffn_gemm=int(op.moe_ffn),peak_ops_per_s=peak,utilization=util,
                main_trace_order=source[(stages[op.scope],op.operator)].order))
    out=['# DeepSeek V2 236B MHA-40等效模型Prefill逐算子对齐','',
         'B=16，Conversation和Code；单列首层Dense block、典型MoE block及全模型累计。采用项目定义的40-head标准MHA替代原MLA，FFN/MoE保持一致；这是性能分析替代配置，不是官方模型，也不宣称输出或精度数学等价。','',
         '## 1. 统一口径','',
         '- Conversation：S=1155，M=BS=18480，T=S(S+1)/2=667590；Code：S=2048，M=32768，T=2098176。',
         '- GEMM `[m,k] x [k,n]`计为2mkn ops，即1 MAC=2 ops，1 GOp=10^9 ops。',
         '- Q×K及P×V按逻辑causal下三角计数：2BHTd_h=2BTd；不计实际tile填充。两者使用同一128维head，逻辑计算量相同。',
         '- RMSNorm按6 equivalent vector ops/element；RoPE按3/rotated scalar；SiLU+multiply按8/active element；scale+softmax按10/valid score。',
         '- Dense首层repeat=1，MoE层repeat=59；final RMSNorm和last-token LM head各once。全模型不是典型MoE层×60。',
         '- 纯计算统计不包含HBM、mesh、embedding lookup、训练/反向或auxiliary loss。独立MoE dispatch为纯通信，计算量0，不列入计算CSV。','',
         '## 2. 光GEMM、电GEMM与Vector算力','',
         '| 路径 | 每chip峰值 | 16-chip Tile峰值 | 利用率 | 当前beta | 映射 |',
         '|---|---:|---:|---:|---|---|',
         f"| 光GEMM | 4575.6 TOPS | {base.PEAK['Optical']/1e12:,.2f} TOPS | {base.UTIL['Optical']:.0%} | beta_optical={base.COMPUTE_BETA['Optical'][1]:g}；beta_optical_moe_ffn={base.COMPUTE_BETA['Optical-MoE-FFN'][1]:g} | 除Q×K外的GEMM，包含router和P×V |",
         f"| 电GEMM | 200 TFLOPS | {base.PEAK['Electrical']/1e12:,.0f} TFLOPS | {base.UTIL['Electrical']:.0%} | beta_electrical_gemm={base.COMPUTE_BETA['Electrical'][1]:g} | Q×K |",
         f"| Vector | 67.5 FP32 TFLOPS | {base.PEAK['Vector']/1e12:,.0f} TFLOPS | {base.UTIL['Vector']:.0%} | beta_electrical_nonlinear={base.COMPUTE_BETA['Vector'][1]:g} | Norm、RoPE、softmax/Top-k、SiLU及逐元素/归并 |",'',
         '首层Dense FFN、attention、router及LM head用常规beta_optical；仅59个MoE层的专家gate/up/down（含shared）用beta_optical_moe_ffn。采用基础对齐配置，不套用naive的1/0.8、1/0.72或gamma依赖。',
         'CSV计算时间=beta×ops/(peak×utilization)，只用于compute-only预算。Vector是H100 FP32峰值代理；equivalent ops不等于真实exp/rsqrt/Top-k吞吐或完整FlashAttention指令数，未加入访存、SFU、同步和跨chip归约时间。','',
         '## 3. 模型结构与激活专家口径','',
         '| 参数 | MHA-40分析配置 |','|---|---:|',
         '| Transformer层数 / Dense首层 / MoE层 | 60 / 1 / 59 |',
         '| hidden d / query及KV heads / head_dim | 5120 / 40 / 128 |',
         '| QKV输出宽度 / O输入宽度 | 15360 / 5120 |',
         '| QK / V head dimension | 128 / 128 |',
         '| RoPE | Q/K完整128维，项目替代模型假设 |',
         '| Dense FFN / expert FFN width | 12288 / 1536 |',
         '| Routed候选专家E / top-k / shared专家 | 160 / 6 / 2 |',
         '| Routed group数 / 保留group数 | 8 / 3 |',
         '| 有效FFN宽度f_active | (6+2)×1536=12288 |',
         '| Vocabulary | 102400 |','',
         '不含MLA的Query/KV down/up投影、latent RMSNorm或共享64维RoPE路径。母模型236B标签保留，但替换attention后不保证仍有精确236B参数。','',
         '路由专家token assignment满足ΣM_e=kM=6M，共享分支处理全部M个token，合计宽度2f_e。每个MoE FFN GEMM的计算量为2M(k+2)df_e=2Mdf_active，而不是2M×160df_e。f_active是总工作量等效，不是一张固定通用dense专家矩阵。假设无capacity padding、无token dropping。','',
         'shared分支可视为合并宽度3072的FFN，输出已归并；routed六路每hidden scalar需要6次乘、5次加，再加一次shared输出，当前归并预算为12Md。','',
         '## 4. 单层与全模型计算量','',
         '| Dataset | 范围 | 光GEMM GOp | 电GEMM GOp | Vector等效GOp | 合计GOp |',
         '|---|---|---:|---:|---:|---:|']
    for dataset,rows in sets.items():
        for label,scope,weighted in [('Dense首层，单层','dense_first',False),('典型MoE，单层','moe_per_layer',False),
                                    ('MoE全部59层','moe_per_layer',True),('Output once','once',True),('全模型，含once',None,True)]:
            v=legacy.totals(rows,scope,weighted)
            out.append(f"| {dataset} | {label} | {v['Optical']/1e9:.6f} | {v['Electrical']/1e9:.6f} | {v['Vector']/1e9:.6f} | **{sum(v.values())/1e9:.6f}** |")
    out+=['','全模型累计=1×Dense首层+59×MoE层+final RMSNorm+last-token LM head。单层三类算力GOp相加是混合运算预算，不称为严格同精度FLOPs。','',
          '## 5. 逐算子明细','']
    for dataset,rows in sets.items():
        out += [f'### {dataset} S={base.DATASETS[dataset]}','']
        for scope,label in (('dense_first','Dense首层，repeat=1'),('moe_per_layer','MoE层，repeat=59'),('once','Output once')):
            out += [f'#### {label}','','| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |',
                    '|---:|---|---|---|---:|---:|---:|']
            for op in (r for r in rows if r.scope==scope):
                out.append(f'| {op.order} | {op.operator} | {DOMAIN[op.domain]} | `{op.formula}` | {op.ops/1e9:.6f} | {op.repeat} | {op.ops*op.repeat/1e9:.6f} |')
            out.append('')
    out += ['## 6. 对齐注意事项','',
            '- MHA40的H×d_h=d=5120，Q×K与P×V都为2BTd。不能混入原128-head MLA的192维QK或16384维O输入。',
            '- 首层Dense FFN宽度与MoE有效宽度恰好均为12288，三个FFN GEMM量相同；MoE额外增加router及归并。Router的2MdE确实依赖全部160个候选；专家FFN只按每token激活的6+2计数。',
            '- Grouped router的10ME+4Mk是当前主trace预算，group selection/Top-k具体比较、扫描和掩码成本没有逐指令展开。非线性预算不是精确GPU运行时间。',
            '- LM head只处理B个末token，不是BS个prompt token；数学GEMM ops需除2才是MAC。不要用236B完整权重参数乘所有tokens来代替激活计算量。',
            '- 主项目中HBM权重读仍统计完整专家池，和本包的激活计算口径不同。权重INT8、KV FP16不会直接改变本表逻辑ops。',
            '- 对齐依据为项目MHA40参数基线及主trace，未修改其计算量、通信或排程。本包不复制naive、overlap、8-block/4-sub或gamma时序。','',
            '机器可读明细：`moe_operator_compute_b16_ds_mha40.csv`。参数来源：`../LLM_Prefill_Model_Parameter_Baseline.md`；逐项对照：`../Prefill_Compute_Trace_B16_DS_MHA40.csv`。','']
    (folder/'DS_V2_MHA40_Operator_Alignment.md').write_text('\n'.join(out),encoding='utf-8')
    headers=list(records[0])
    Path(output_json).write_text(json.dumps(dict(output_directory=str(folder),filename='moe_operator_compute_b16_ds_mha40.csv',
                                              headers=headers,rows=[[r[k] for k in headers] for r in records]),
                               ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print('Verified',len(records),'MHA40 compute rows.')
    for dataset,rows in sets.items():
        print(dataset,'full-model GOp',sum(legacy.totals(rows,weighted=True).values())/1e9)


if __name__=='__main__':
    prepare(sys.argv[1])
