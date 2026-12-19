"""Root-cause check and summary of results used by the README, report and web dashboard.
Run after notebooks 01, 06, 07, 08 and 09:  python src/collect_results.py
"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = str(ROOT / 'data' / 'processed') + '/'; R = str(ROOT / 'reports') + '/'
L=pd.read_parquet(P+'01_loans.parquet'); CR=pd.read_parquet(P+'01_credit_reference_pulls.parquet'); Pay=pd.read_parquet(P+'01_payments.parquet'); S=pd.read_parquet(P+'01_sms_reminders.parquet')
F=pd.read_parquet(P+'06_features.parquet'); SC=pd.read_parquet(P+'08_scores_explained.parquet'); plan=pd.read_parquet(P+'09_contact_plan.parquet')
out={}
# baseline
b=pd.read_csv(R+'01_baseline.csv'); out['baseline']=b.round(4).to_dict('records')
# root cause
m=L[['loan_id','customer_id','disbursement_date']].merge(CR,on='customer_id'); m=m[m.pull_date<=m.disbursement_date].sort_values('pull_date').groupby('loan_id').last()
L=L.join(m[['credit_score']],on='loan_id'); L['dq']=L.disbursement_date.dt.to_period('Q').astype(str); L['dueq']=L.due_date.dt.to_period('Q').astype(str)
out['borrower_quality']=L.groupby('dq').agg(loans=('loan_id','size'),avg_score=('credit_score','mean'),low_score_share=('credit_score',lambda s:(s<450).mean())).round(3).reset_index().to_dict('records')
mm=L[L.matured & (L.dueq<'2026Q4')].copy()
cuts=mm.credit_score.quantile([.25,.5,.75]).values
mm['band']=pd.cut(mm.credit_score,[-1,*cuts,2000],labels=['Lowest quarter','Second','Third','Highest quarter'])
out['ontime_by_score']=mm.pivot_table(index='band',columns='dueq',values='on_time',aggfunc='mean').round(4).reset_index().to_dict('records')
Pay['due']=Pay.loan_id.map(L.set_index('loan_id').due_date)
proc=Pay[Pay.payment_datetime_local.dt.normalize()<=Pay.due].sort_values('payment_datetime_local').groupby('loan_id').processor.last()
mm['proc']=mm.loan_id.map(proc)
auto=mm[mm.repayment_method=='Card auto-debit']
out['autodebit_by_processor']=auto.groupby(['dueq',auto.proc.fillna('No attempt')]).on_time.agg(['mean','size']).round(4).reset_index().rename(columns={'proc':'processor'}).to_dict('records')
out['ontime_by_method']=mm.pivot_table(index='repayment_method',columns='dueq',values='on_time',aggfunc='mean').round(4).reset_index().to_dict('records')
# counterfactual Q3
q1,q3=mm[mm.dueq=='2026Q1'],mm[mm.dueq=='2026Q3']
on_q1,on_q3=q1.on_time.mean(),q3.on_time.mean()
procA_q1=q1[(q1.repayment_method=='Card auto-debit')].on_time.mean()
# fix processor: auto-debit loans in Q3 at Q1 auto-debit rate
cf1=q3.on_time.copy().astype(float); ad=q3.repayment_method=='Card auto-debit'
gain_proc=(procA_q1-q3[ad].on_time.mean())*ad.mean()
man=q3.repayment_method!='Card auto-debit'; man_q1=q1[q1.repayment_method!='Card auto-debit'].on_time.mean()
gain_man=(man_q1-q3[man].on_time.mean())*man.mean()
# score-mix effect: reweight Q3 by Q1 score band mix
w=q1.band.value_counts(normalize=True); r3=q3.groupby('band').on_time.mean(); mix_q3_at_q1mix=(r3*w).sum()
out['decomposition']={'on_time_q1':on_q1,'on_time_q3':on_q3,'drop_pts':(on_q1-on_q3)*100,
  'auto_debit_share_q3':ad.mean(),'auto_debit_ontime_q1':procA_q1,'auto_debit_ontime_q3':q3[ad].on_time.mean(),'gain_if_autodebit_back_pts':gain_proc*100,
  'manual_ontime_q1':man_q1,'manual_ontime_q3':q3[man].on_time.mean(),'gain_if_manual_back_pts':gain_man*100,
  'q3_with_q1_borrower_mix':mix_q3_at_q1mix,'mix_effect_pts':(mix_q3_at_q1mix-on_q3)*100}
# sms route by month
s=S[S.message_type.isin(['PRE_DUE_REMINDER','DUE_DAY_REMINDER'])].copy(); s['month']=s.send_datetime_local.dt.to_period('M').astype(str)
sr=s.groupby('month').apply(lambda d: pd.Series({'route_a_delivered':(d[d.sms_route=='ROUTE_A'].delivery_status=='DELIVERED').mean(),'route_b_delivered':(d[d.sms_route=='ROUTE_B'].delivery_status=='DELIVERED').mean() if (d.sms_route=='ROUTE_B').any() else None,'route_b_share':(d.sms_route=='ROUTE_B').mean()})).reset_index()
out['sms_route']=sr.round(4).to_dict('records')
pm=Pay.copy(); pm['month']=pm.payment_datetime_local.dt.to_period('M').astype(str)
out['payment_fail_by_processor']=pm.groupby(['month','processor']).payment_status.apply(lambda x:(x=='Failed').mean()).round(4).reset_index().rename(columns={'payment_status':'fail_rate'}).to_dict('records')
# model
out['test_results']=pd.read_csv(R+'07_test_results.csv').round(4).to_dict('records')
cfg8=json.load(open(str(ROOT / 'artifacts' / '08_model_config.json'))); out['final_model']=cfg8
te=SC[SC.split=='test']; out['bands_test']=te.groupby('risk_band').agg(loans=('loan_id','size'),roll_rate=('rolled','mean')).round(4).reset_index().to_dict('records')
# gains curve final model on test
y=te.rolled.values; s_=te.roll_score.values; o=np.argsort(-s_); cum=np.cumsum(y[o])/y.sum()
out['gains']=[{'share':q,'found':float(cum[max(int(round(len(y)*q))-1,0)]) if q>0 else 0.0} for q in np.round(np.linspace(0,1,21),2)]
lab=F[F.labelled]; cus=pd.read_parquet(P+'01_customers.parquet').set_index('customer_id')
ln=te.customer_id.map(cus.last_name).rank(method='first'); o2=np.argsort(ln.values); cum2=np.cumsum(y[o2])/y.sum()
out['gains_alpha']=[{'share':q,'found':float(cum2[max(int(round(len(y)*q))-1,0)]) if q>0 else 0.0} for q in np.round(np.linspace(0,1,21),2)]
coef=pd.read_csv(R+'07_coefficients.csv'); out['coefficients']=coef.round(4).to_dict('records')
out['signal']=pd.read_csv(R+'06_feature_signal.csv').head(12).round(4).to_dict('records')
fair=pd.read_csv(R+'08_fairness_by_group.csv'); out['fairness']=fair.round(4).fillna('').to_dict('records')
# step 9
out['early_call']=pd.read_csv(R+'09_early_call_effects.csv').round(4).to_dict('records')
out['channels']=pd.read_csv(R+'09_channel_effects.csv').round(4).fillna('').to_dict('records')
out['uplift']=pd.read_csv(R+'09_uplift.csv').round(1).to_dict('records')
out['strategy']=pd.read_csv(R+'09_contact_strategy.csv').to_dict('records')
out['plan_summary']=plan.groupby(['agent_queue','segment']).agg(loans=('loan_id','size'),amount_due=('total_repayable_gbp','sum'),avg_risk=('roll_score','mean')).round(3).reset_index().to_dict('records')
# alphabet groups
K=pd.read_parquet(P+'01_agent_calls.parquet'); due=lab.set_index('loan_id').due_date
K=K[K.loan_id.isin(lab.loan_id)]; K['day']=(K.call_datetime_local.dt.normalize()-K.loan_id.map(due)).dt.days
fc=K.groupby('loan_id').day.min(); l2=lab.merge(SC[['loan_id','roll_score']],on='loan_id'); l2['fc']=l2.loan_id.map(fc)
l2['ini']=l2.customer_id.map(cus.last_name).str[0]
out['alphabet']=l2.groupby('ini').agg(loans=('loan_id','size'),roll_rate=('rolled','mean'),first_call=('fc','median'),pred=('roll_score','mean')).query('loans>=50').round(4).reset_index().to_dict('records')
l2['pos']=l2.customer_id.map(cus.last_name).rank(pct=True); l2['third']=pd.cut(l2.pos,[0,1/3,2/3,1],labels=['A-G','H-O','P-Z'])
out['alphabet_thirds']=l2.groupby('third').agg(loans=('loan_id','size'),pred=('roll_score','mean'),first_call=('fc','median'),roll_rate=('rolled','mean')).round(4).reset_index().astype({'third':str}).to_dict('records')
c=K.copy(); c['h']=c.call_datetime_local.dt.hour; c=c.merge(lab[['loan_id','phone_valid']],on='loan_id'); c=c[c.phone_valid==1]
out['reach_by_hour']=c.groupby('h').call_outcome.apply(lambda s:s.str.startswith('Spoke').mean()).round(4).reset_index().rename(columns={'h':'hour','call_outcome':'reached'}).to_dict('records')
out['counts']={'loans':int(len(L)),'customers':int(L.customer_id.nunique()),'late_loans':int(len(F)),'labelled':int(F.labelled.sum()),'calls':int(len(K)),'snapshot':'2026-11-04','open_overdue_plan':int(len(plan))}
json.dump(out,open(ROOT / 'reports' / 'results_summary.json', 'w'),indent=1,default=str)
d=out['decomposition']; print({k:round(v,4) for k,v in d.items()})
