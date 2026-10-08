"""Independent DeepSeek-V2 MLA/MoE operation counts, reconciled to main trace."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import generate_prefill_trace as base

MODEL='DeepSeek-V2 236B'
B=16
L=60
D=5120
H=128
RQ=1536
RKV=512
DR=64
DN=128
DQ=DN+DR
DV=128
FD=12288
FE=1536
E=160
K=6
SHARED=2
FA=(K+SHARED)*FE
VOCAB=102400
DOMAIN={'Optical':'Optical GEMM','Electrical':'Electrical GEMM','Vector':'Electrical nonlinear/vector'}


@dataclass(frozen=True)
class Op:
    order:int
    scope:str
    operator:str
    kind:str
    domain:str
    formula:str
    shape:str
    ops:int
    repeat:int
    moe_ffn:bool=False
    note:str=''


def operators(sequence):
    m=B*sequence
    t=sequence*(sequence+1)//2
    rows=[]
    def add(scope,name,domain,formula,shape,ops,repeat,moe=False,note=''):
        rows.append(Op(len(rows)+1,scope,name,'GEMM' if domain!='Vector' else 'Nonlinear/vector',
                       domain,formula,shape,int(ops),repeat,moe,note))
    for scope,repeat in (('dense_first',1),('moe_per_layer',59)):
        add(scope,'Attention RMSNorm','Vector','6*M*d','[M,d]',6*m*D,repeat)
        add(scope,'Query down projection','Optical','2*M*d*r_q','[M,d] x [d,r_q]',2*m*D*RQ,repeat)
        add(scope,'Query latent RMSNorm','Vector','6*M*r_q','[M,r_q]',6*m*RQ,repeat)
        add(scope,'Query up projection','Optical','2*M*r_q*H*d_qk','[M,r_q] x [r_q,H*d_qk]',2*m*RQ*H*DQ,repeat)
        add(scope,'KV down projection','Optical','2*M*d*(r_kv+d_rope)','[M,d] x [d,r_kv+d_rope]',2*m*D*(RKV+DR),repeat)
        add(scope,'KV latent RMSNorm','Vector','6*M*r_kv','[M,r_kv]',6*m*RKV,repeat)
        add(scope,'KV up projection','Optical','2*M*r_kv*H*(d_nope+d_v)','[M,r_kv] x [r_kv,H*(d_nope+d_v)]',
            2*m*RKV*H*(DN+DV),repeat,note='Output splits into expanded non-RoPE K and V; shared 64-d RoPE K is not up-projected.')
        add(scope,'Decoupled Q/K RoPE','Vector','3*M*(H*d_rope+d_rope)','Q rope:[M,H,64]; shared K rope:[M,64]',
            3*m*(H*DR+DR),repeat,note='RoPE is computed once for the shared K component, not 128 times.')
        add(scope,'Q×Kᵀ (192-dim MLA)','Electrical','2*B*H*T*d_qk','[B,H,S,192] x [B,H,192,S], causal',
            2*B*H*t*DQ,repeat,note='Expanded MLA prefill path; logical causal lower triangle only.')
        add(scope,'Scale + causal softmax','Vector','10*B*H*T','[B,H,S,S], causal valid positions',10*B*H*t,repeat,
            note='Equivalent-op budget, not measured SFU throughput or an exact FlashAttention instruction count.')
        add(scope,'Attention probability × V','Optical','2*B*H*T*d_v','[B,H,S,S] x [B,H,S,128], causal',
            2*B*H*t*DV,repeat,note='QK uses 192 dimensions, while PV uses 128; their operation counts differ.')
        add(scope,'Attention output projection','Optical','2*M*(H*d_v)*d','[M,16384] x [16384,5120]',2*m*H*DV*D,repeat)
        add(scope,'Attention residual add','Vector','M*d','[M,d] + [M,d]',m*D,repeat)
        add(scope,'FFN/MoE RMSNorm','Vector','6*M*d','[M,d]',6*m*D,repeat)
        moe=scope=='moe_per_layer'
        if moe:
            add(scope,'MoE gate/router linear','Optical','2*M*d*E','[M,5120] x [5120,160]',2*m*D*E,repeat,
                note='Router GEMM uses regular optical beta, not electrical GEMM or MoE-FFN beta.')
            add(scope,'Grouped router softmax + Top-k','Vector','10*M*E + 4*M*k','[M,160], select top-6 via grouped routing',
                10*m*E+4*m*K,repeat,note='Matches trace proxy; group selection and candidate scanning are not separately costed.')
        width=FA if moe else FD
        symbolic='f_active' if moe else 'f_dense'
        for name in ('SwiGLU gate projection(s)','SwiGLU up projection(s)'):
            add(scope,name,'Optical',f'2*M*d*{symbolic}',
                '[M_e,d] x [d,f_e] routed; [M,d] x [d,2*f_e] shared' if moe else '[M,d] x [d,f_dense]',
                2*m*D*width,repeat,moe,note='Summed work of top-6 routed plus 2 shared experts; not all 160 candidates.' if moe else '')
        add(scope,'SiLU + element-wise multiply','Vector',f'8*M*{symbolic}',
            '[M,f_active] equivalent active elements' if moe else '[M,f_dense]',8*m*width,repeat)
        add(scope,'SwiGLU down projection(s)','Optical',f'2*M*{symbolic}*d',
            '[M_e,f_e] x [f_e,d] routed; [M,2*f_e] x [2*f_e,d] shared' if moe else '[M,f_dense] x [f_dense,d]',
            2*m*width*D,repeat,moe,note='Work aggregation is not a single universal dense expert matrix.' if moe else '')
        if moe:
            add(scope,'Gate-weight reduce + shared-expert add','Vector','(2*k-1+1)*M*d = 12*M*d',
                '6 routed outputs weighted/reduced; add the combined shared output',12*m*D,repeat,
                note='6 multiplies + 5 routed adds + 1 shared-output add per hidden scalar.')
        add(scope,'FFN residual add','Vector','M*d','[M,d] + [M,d]',m*D,repeat)
    add('once','Final RMSNorm','Vector','6*M*d','[M,d]',6*m*D,1)
    add('once','LM head (last token/sequence)','Optical','2*B*d*V','[B,5120] x [5120,102400]',2*B*D*VOCAB,1)
    return rows


def verify(rows,dataset):
    scope_stage={'dense_first':'Dense block 0 ×1','moe_per_layer':'MoE block ×59','once':'Output'}
    source=base.trace_deepseek(dataset,base.DATASETS[dataset])
    matching={(r.stage,r.operator):r for r in source if r.domain in base.PEAK}
    assert len(rows)==len(matching)==43
    for op in rows:
        reference=matching[(scope_stage[op.scope],op.operator)]
        assert (op.ops,op.repeat,op.domain,op.moe_ffn)==(reference.ops_per_repeat,reference.repeat,reference.domain,reference.is_moe_ffn_gemm)
    with (ROOT/'Prefill_Compute_Trace_B16.csv').open(encoding='utf-8-sig',newline='') as f:
        saved=[r for r in csv.DictReader(f) if r['model']==MODEL and r['dataset']==dataset and r['domain'] in base.PEAK]
    assert sum(op.ops*op.repeat for op in rows)==sum(round(float(r['total_ops'])) for r in saved)


def totals(rows,scope=None,weighted=False):
    result={domain:0 for domain in DOMAIN}
    for op in rows:
        if scope is None or op.scope==scope:
            result[op.domain]+=op.ops*(op.repeat if weighted else 1)
    return result


def prepare(output_json):
    folder=Path(__file__).resolve().parent
    records=[]
    sets={}
    for dataset,s in base.DATASETS.items():
        rows=operators(s)
        verify(rows,dataset)
        sets[dataset]=rows
        for op in rows:
            group='Optical-MoE-FFN' if op.moe_ffn else op.domain
            beta_name,beta=base.COMPUTE_BETA[group]
            rate=base.PEAK[op.domain]*base.UTIL[op.domain]
            records.append(dict(model=MODEL,dataset=dataset,batch=B,sequence=s,tokens_M=B*s,
                causal_pairs_T=s*(s+1)//2,layers=L,hidden_d=D,heads_H=H,qk_head_dim=DQ,v_head_dim=DV,
                q_rank=RQ,kv_rank=RKV,dense_ffn_dim=FD,expert_ffn_dim=FE,routed_experts=E,
                routed_top_k=K,shared_experts=SHARED,active_ffn_width=FA,vocab=VOCAB,
                order=op.order,scope=op.scope,operator=op.operator,kind=op.kind,compute_domain=DOMAIN[op.domain],
                formula=op.formula,shape=op.shape,repeat=op.repeat,ops_per_invocation=op.ops,
                GOp_per_invocation=op.ops/1e9,total_ops=op.ops*op.repeat,total_GOp=op.ops*op.repeat/1e9,
                compute_beta_name=beta_name,compute_beta=beta,peak_ops_per_s=base.PEAK[op.domain],
                utilization=base.UTIL[op.domain],base_compute_time_per_invocation_us=op.ops/rate*1e6,
                base_compute_total_time_us=op.ops*op.repeat/rate*1e6,
                ideal_time_per_invocation_us=beta*op.ops/rate*1e6,
                ideal_total_time_us=beta*op.ops*op.repeat/rate*1e6,note=op.note))
    out=['# DeepSeek V2 236B MoE模型Prefill逐算子计算量对齐', '',
         'B=16，覆盖Conversation与Code。采用当前项目的原128-head展开式MLA prefill路径，区分首层dense block与其余59层MoE block；不使用MHA40等效模型或naive排程。', '',
         '## 1. 统一口径', '',
         '- Conversation：S=1155，M=B×S=18480，T=S(S+1)/2=667590。Code：S=2048，M=32768，T=2098176。',
         '- GEMM `[m,k] x [k,n]`为2mkn ops，即1 MAC=2 ops；1 GOp=10^9 ops。Attention按逻辑causal下三角计数，不计实际tile填充。',
         '- RMSNorm为6 equivalent ops/element，RoPE为3/rotated scalar，SiLU+multiply为8/active element，scale+softmax为10/valid score。路由与专家归并沿用主trace的equivalent-op预算。',
         '- `GOp/次`是单层一次调用或once调用；累计GOp=GOp/次×repeat。Dense首层repeat=1，MoE层repeat=59；final norm及last-token LM head各执行一次。',
         '- 不计HBM、mesh、embedding lookup流量或独立MoE dispatch；dispatch是纯通信、计算量为0，不放入纯计算明细。无训练、反向和auxiliary loss。', '',
         '## 2. 算力与计算路径', '',
         '| 路径 | 每chip | 16-chip Tile | 利用率 | beta | 算子映射 |',
         '|---|---:|---:|---:|---|---|',
         f"| 光GEMM | 4575.6 TOPS | {base.PEAK['Optical']/1e12:,.2f} TOPS | 100% | beta_optical={base.COMPUTE_BETA['Optical'][1]:g}; beta_optical_moe_ffn={base.COMPUTE_BETA['Optical-MoE-FFN'][1]:g} | 除Q×K外的所有GEMM，包括router、P×V |",
         f"| 电GEMM | 200 TFLOPS | {base.PEAK['Electrical']/1e12:,.0f} TFLOPS | 100% | beta_electrical_gemm={base.COMPUTE_BETA['Electrical'][1]:g} | 仅Q×K |",
         f"| Vector | 67.5 FP32 TFLOPS | {base.PEAK['Vector']/1e12:,.0f} TFLOPS | 100% | beta_electrical_nonlinear={base.COMPUTE_BETA['Vector'][1]:g} | RMSNorm、RoPE、softmax/Top-k、SiLU及逐元素/归并 |", '',
         '仅MoE ×59中的专家gate/up/down使用beta_optical_moe_ffn；首层dense FFN、MLA投影、router和LM head使用常规beta_optical。CSV时间=beta×ops/(peak×utilization)，是compute-only预算，不是端到端latency。', '',
         'Vector采用H100 FP32峰值代理，不代表exp、rsqrt、reduction或Top-k具有相同真实吞吐；未加入非线性实际访存、SFU限制、启动或跨chip归约时间。权重INT8与KV FP16是项目性能假设，不改变本表数学运算量。', '',
         '## 3. 模型参数', '',
         '结构参数对应[官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json)。236B为总参数档位、约21B为每token激活参数，参见[DeepSeek-V2论文](https://arxiv.org/abs/2405.04434)。', '',
         '| 参数 | 值 |', '|---|---:|',
         '| Layers / dense首层 / MoE层 | 60 / 1 / 59 |', '| d / Query heads | 5120 / 128 |',
         '| Query rank / KV rank | 1536 / 512 |', '| QK non-RoPE / RoPE / 合计维度 | 128 / 64 / 192 |',
         '| V head dimension | 128 |', '| Q up宽度 / KV down宽度 / KV up宽度 | 24576 / 576 / 32768 |',
         '| O projection输入宽度 | 16384 |', '| Dense FFN width / Expert FFN width | 12288 / 1536 |',
         '| Routed专家 / 每token Top-k / Shared专家 | 160 / 6 / 2 |', '| 分组数 / 选取group数 | 8 / 3 |',
         '| 每token有效FFN宽度 f_active | (6+2)×1536=12288 |', '| Vocabulary | 102400 |', '',
         '符号：d_qk=192，d_v=128，d_nope=128，d_rope=64，r_q=1536，r_kv=512，f_dense=12288，f_e=1536，E=160，k=6，f_active=12288，V=102400。', '',
         '路由专家输入为`[M_e,d]`，所有路由专家的token assignment满足ΣM_e=6M；共享专家处理全部M个token，合计宽度2f_e。每个FFN GEMM总工作量=2M×(6+2)×d×f_e，不乘160；f_active仅是工作量等效，不是一张固定dense矩阵。假设无capacity padding、无token dropping。', '',
         '## 4. 单层与全模型计算量', '',
         '| Dataset | 范围 | 光GEMM GOp | 电GEMM GOp | Vector等效GOp | 合计GOp |',
         '|---|---|---:|---:|---:|---:|']
    for dataset,rows in sets.items():
        for label,scope,weighted in [('首层dense，单层','dense_first',False),('典型MoE，单层','moe_per_layer',False),
                                     ('MoE全部59层','moe_per_layer',True),('Output once','once',True),('全模型，含once',None,True)]:
            values=totals(rows,scope,weighted)
            out.append(f"| {dataset} | {label} | {values['Optical']/1e9:.6f} | {values['Electrical']/1e9:.6f} | {values['Vector']/1e9:.6f} | **{sum(values.values())/1e9:.6f}** |")
    out += ['', '全模型累计=1×dense block + 59×MoE block + final RMSNorm + last-token LM head。不能把典型MoE层直接乘60。', '',
            '## 5. 逐算子明细', '']
    for dataset,rows in sets.items():
        out += [f'### {dataset} S={base.DATASETS[dataset]}','']
        for scope,label in (('dense_first','Dense block 0，repeat=1'),('moe_per_layer','MoE block，repeat=59'),('once','Output once')):
            out += [f'#### {label}','','| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |',
                    '|---:|---|---|---|---:|---:|---:|']
            for op in (r for r in rows if r.scope==scope):
                out.append(f'| {op.order} | {op.operator} | {DOMAIN[op.domain]} | `{op.formula}` | {op.ops/1e9:.6f} | {op.repeat} | {op.ops*op.repeat/1e9:.6f} |')
            out.append('')
    out += ['## 6. 对齐注意事项','',
            '- MLA中H×d_qk=24576、H×d_v=16384，都不等于hidden d=5120。Q×K=2BHT×192，P×V=2BHT×128；前者是后者1.5倍，不能套Dense模型的2BTd。',
            '- Query/KV latent投影、latent RMSNorm和共享RoPE均保留；KV latent cache小，不等于prefill的Query头数减少。',
            '- 每个专家为SwiGLU，包含gate/up/down三个GEMM。首层dense FFN宽度与MoE有效宽度恰好同为12288，所以三项GEMM量相同；MoE另外增加router与归并开销。',
            '- Grouped router预算10ME+4Mk、归并预算12Md为主trace简化计数。官方group-limited routing的具体扫描/比较、YaRN及实现特定指令不逐条展开；非线性数值不是严格FLOPs。',
            '- LM head仅处理B个末token；不计所有M个prompt token的logits。不把辅助路由训练损失或236B完整权重全部视为每token参与计算。',
            '- 本包只提供计算量及compute-only算力口径，不复制naive、overlap、gamma依赖或HBM排程。机器可读明细见`moe_operator_compute_b16.csv`，采用与Dense包相同的基本字段并补充MLA/MoE参数。','']
    (folder/'README.md').write_text('\n'.join(out),encoding='utf-8')
    headers=list(records[0])
    Path(output_json).write_text(json.dumps(dict(output_directory=str(folder),filename='moe_operator_compute_b16.csv',
                                              headers=headers,rows=[[r[k] for k in headers] for r in records]),
                               ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print('Verified',len(records),'compute rows against main trace.')
    for dataset,rows in sets.items():
        print(dataset,'full-model GOp',sum(totals(rows,weighted=True).values())/1e9)


if __name__=='__main__':
    prepare(sys.argv[1])
