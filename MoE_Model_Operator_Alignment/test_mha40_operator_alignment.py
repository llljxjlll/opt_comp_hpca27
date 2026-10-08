"""Check requested alignment export against formulas and saved main trace."""
import ast
import csv
import math
import operator
from pathlib import Path
import unittest


ARITHMETIC={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Pow:operator.pow}


def calculate(node,variables):
    if isinstance(node,ast.Expression):return calculate(node.body,variables)
    if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)):return node.value
    if isinstance(node,ast.Name):return variables[node.id]
    if isinstance(node,ast.BinOp) and type(node.op) in ARITHMETIC:
        return ARITHMETIC[type(node.op)](calculate(node.left,variables),calculate(node.right,variables))
    raise ValueError('Unsupported formula syntax')


class AlignmentTests(unittest.TestCase):
    def test_exported_formulas_parameters_and_totals(self):
        folder=Path(__file__).resolve().parent
        with (folder/'moe_operator_compute_b16_ds_mha40.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        with (folder.parent/'Prefill_Compute_Trace_B16_DS_MHA40.csv').open(encoding='utf-8-sig',newline='') as f:
            source=[r for r in csv.DictReader(f) if r['domain'] in ('Optical','Electrical','Vector')]
        self.assertEqual(len(rows),66)
        self.assertEqual(len(source),66)
        domains={'Optical GEMM':'Optical','Electrical GEMM':'Electrical','Electrical nonlinear/vector':'Vector'}
        for dataset,s in (('Conversation',1155),('Code',2048)):
            selected=[r for r in rows if r['dataset']==dataset]
            self.assertEqual(len(selected),33)
            params={'B':16,'M':16*s,'T':s*(s+1)//2,'d':5120,'H':40,'d_h':128,
                    'f_active':12288,'f_dense':12288,'k':6,'E':160,'V':102400}
            for r in selected:
                self.assertEqual((r['batch'],r['heads_H'],r['head_dim'],r['hidden_d']),('16','40','128','5120'))
                expected=calculate(ast.parse(r['formula'].split('=')[0].strip(),mode='eval'),params)
                self.assertEqual(int(r['ops_per_invocation']),expected,r['operator'])
                self.assertEqual(int(r['total_ops']),expected*int(r['repeat']))
                self.assertTrue(math.isclose(float(r['total_GOp']),expected*int(r['repeat'])/1e9))
                src=next(t for t in source if t['dataset']==dataset and int(t['order'])==int(r['main_trace_order']))
                self.assertEqual(r['operator'],src['operator'])
                self.assertEqual(domains[r['compute_domain']],src['domain'])
                self.assertEqual(int(r['ops_per_invocation']),round(float(src['ops_per_repeat'])))
                self.assertEqual(r['repeat'],src['repeat'])
            qk=[r for r in selected if r['operator']=='Q×Kᵀ (40-head MHA)']
            pv=[r for r in selected if r['operator']=='Attention probability × V']
            self.assertEqual([r['ops_per_invocation'] for r in qk],[r['ops_per_invocation'] for r in pv])
            self.assertFalse(any('latent' in r['operator'] or 'down projection' in r['operator'] and r['operator'].startswith(('Query','KV')) for r in selected))
            expert=[r for r in selected if r['is_moe_ffn_gemm']=='1']
            self.assertEqual(len(expert),3)
            self.assertTrue(all(r['repeat']=='59' and r['compute_beta_name']=='beta_optical_moe_ffn' for r in expert))
            router=next(r for r in selected if r['operator']=='MoE gate/router linear')
            self.assertEqual((router['compute_domain'],router['compute_beta_name']),('Optical GEMM','beta_optical'))
            self.assertEqual(sum(int(r['total_ops']) for r in selected),
                             sum(round(float(r['total_ops'])) for r in source if r['dataset']==dataset))


if __name__=='__main__':unittest.main()
