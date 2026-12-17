# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 139
# VISUALLIMIT — Statistical Exploratory Data Analysis
import numpy as np
import pandas as pd
from scipy import stats

B = 2000
rng = np.random.default_rng(SEED)
stat_tables, stat_figures = {}, []
K = ['dataset','condition_normalized','category']
bench = human_benchmark_df.copy()
assert len(bench) == 7360 and bench.human_trials.eq(4).all()
assert not bench.duplicated(IMAGE_KEYS).any()
# Conditional on observed raters: resample whole images within design strata.
# All four ratings travel together; no claim of population-level rater inference.
boot = {}
for key, g in bench.groupby(K, observed=True):
    x = g.human_accuracy.to_numpy(float)
    boot[key] = x[rng.integers(len(x), size=(B,len(x)))].mean(axis=1)
strata = bench.groupby(K, observed=True).human_accuracy.agg(['size','mean']).reset_index()

def estimate(g):
    keys = list(g[K].itertuples(index=False,name=None))
    w = g['size'].to_numpy(float); w /= w.sum()
    draws = w @ np.stack([boot[k] for k in keys])
    return float(w @ g['mean'].to_numpy()), draws

def interval(draws):
    return np.quantile(draws,[.025,.975])

ci_rows=[]
for level, cols in [('overall',[]),('dataset',['dataset']),('condition',K[:2]),('category',['category']),('dataset_category',['dataset','category']),('condition_category',K)]:
    groups = strata.groupby(cols, observed=True) if cols else [((),strata)]
    for key,g in groups:
        key = key if isinstance(key,tuple) else (key,)
        point, draws = estimate(g); lo,hi=interval(draws)
        ci_rows.append(dict(level=level,**dict(zip(cols,key)),images=int(g['size'].sum()),accuracy=point,ci_low=lo,ci_high=hi))
stat_accuracy_ci_df=pd.DataFrame(ci_rows)
stat_tables['117_accuracy_bootstrap_ci']=stat_accuracy_ci_df

# Category-standardized contrasts; independent image groups, not paired images.
# Permutation tests shuffle image scores within category (or condition for category contrasts).
# Exchangeability is an assumption; results are exploratory, conditional on observed raters.
def contrast(groups, label, family, **meta):
    diffs=[]; draws=[]; perms=[]; effects=[]
    for a,b in groups:
        a=np.asarray(a,float); b=np.asarray(b,float)
        diffs.append(b.mean()-a.mean())
        draws.append(b[rng.integers(len(b),size=(B,len(b)))].mean(1)-a[rng.integers(len(a),size=(B,len(a)))].mean(1))
        pool=np.r_[a,b]; n=len(a)
        order=np.argsort(rng.random((B,len(pool))),axis=1)
        shuffled=pool[order]
        perms.append(shuffled[:,n:].mean(1)-shuffled[:,:n].mean(1))
        effects.append(np.sign(b[:,None]-a[None,:]).mean())
    d=float(np.mean(diffs)); lo,hi=interval(np.mean(draws,axis=0)); null=np.mean(perms,axis=0)
    return dict(family=family,comparison=label,**meta,strata=len(groups),difference_pp=100*d,ci_low_pp=100*lo,ci_high_pp=100*hi,cliffs_delta=float(np.mean(effects)),p_value=(1+np.count_nonzero(np.abs(null)>=abs(d)-1e-12))/(B+1))

rows=[]
for dataset in DATASET_ORDER:
    g=bench[bench.dataset.eq(dataset)]
    order=CONDITION_ORDER[dataset]
    pairs=list(dict.fromkeys([(order[0],c) for c in order[1:]]+list(zip(order[:-1],order[1:]))))
    for a,b in pairs:
        groups=[(g.loc[g.category.eq(c)&g.condition_normalized.eq(a),'human_accuracy'],g.loc[g.category.eq(c)&g.condition_normalized.eq(b),'human_accuracy']) for c in CATEGORY_ORDER]
        rows.append(contrast(groups,f'{a} → {b}','condition',dataset=dataset,reference=a,target=b))
# Dataset comparisons: reference conditions only, not equivalent distortion strengths.
from itertools import combinations
for a,b in combinations(DATASET_ORDER,2):
    ga=bench[bench.dataset.eq(a)&bench.is_reference]; gb=bench[bench.dataset.eq(b)&bench.is_reference]
    # If source IDs overlap across datasets, do not apply independent-group inference.
    overlap=len(set(ga.source_id)&set(gb.source_id))
    groups=[(ga.loc[ga.category.eq(c),'human_accuracy'],gb.loc[gb.category.eq(c),'human_accuracy']) for c in CATEGORY_ORDER]
    if overlap:
        rows.append(dict(family='dataset_reference',comparison=f'{a} → {b}',reference=a,target=b,strata=len(groups),difference_pp=100*np.mean([y.mean()-x.mean() for x,y in groups]),shared_sources=overlap,p_value=np.nan))
    else:
        rows.append(contrast(groups,f'{a} → {b}','dataset_reference',reference=a,target=b,shared_sources=0))
# Category comparisons within each dataset, controlling for condition.
for dataset in DATASET_ORDER:
    g=bench[bench.dataset.eq(dataset)]
    for a,b in combinations(CATEGORY_ORDER,2):
        groups=[(g.loc[g.category.eq(a)&g.condition_normalized.eq(c),'human_accuracy'],g.loc[g.category.eq(b)&g.condition_normalized.eq(c),'human_accuracy']) for c in CONDITION_ORDER[dataset]]
        rows.append(contrast(groups,f'{a} → {b}','category',dataset=dataset,reference=a,target=b))
stat_contrasts_df=pd.DataFrame(rows)

def holm(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan); idx=np.flatnonzero(np.isfinite(p)); idx=idx[np.argsort(p[idx])]
    out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(idx),0,-1)))
    return out
stat_contrasts_df['p_holm']=stat_contrasts_df.groupby('family',observed=True).p_value.transform(holm)
stat_contrasts_df['p_holm_global']=holm(stat_contrasts_df.p_value)
stat_tables['118_statistical_contrasts']=stat_contrasts_df

# Participant sensitivity: leave one observed participant out within each dataset.
t=participant_df.copy(); t['correct_numeric']=t.is_correct.astype(int)
loo=[]; rt_rows=[]
for dataset,g in t.groupby('dataset',observed=True):
    for subj,h in g.groupby('subj',observed=True):
        rest=g[g.subj.ne(subj)]
        for condition in CONDITION_ORDER[dataset]:
            full=g[g.condition_normalized.eq(condition)]; reduced=rest[rest.condition_normalized.eq(condition)]
            loo.append(dict(dataset=dataset,excluded_subject=subj,condition_normalized=condition,full_accuracy=full.correct_numeric.mean(),loo_accuracy=reduced.correct_numeric.mean(),difference_pp=100*(reduced.correct_numeric.mean()-full.correct_numeric.mean())))
        valid=h[h.rt_valid]
        for metric in ['rt_clean','rt_without_outliers']:
            a=valid.loc[valid.correct_numeric.eq(1),metric].dropna(); b=valid.loc[valid.correct_numeric.eq(0),metric].dropna()
            rt_rows.append(dict(dataset=dataset,subj=subj,metric=metric,correct_n=len(a),incorrect_n=len(b),correct_median=a.median(),incorrect_median=b.median(),difference_s=b.median()-a.median()))
stat_loo_df=pd.DataFrame(loo); stat_rt_participant_df=pd.DataFrame(rt_rows)
stat_tables['119_leave_one_participant_out']=stat_loo_df
stat_tables['120_participant_rt_effects']=stat_rt_participant_df
# RT effect conditional on image: compare correct and incorrect responses on mixed-outcome images.
rt_effects=[]
for metric in ['rt_clean','rt_without_outliers']:
    valid=t.loc[t.rt_valid].dropna(subset=[metric])
    wide=valid.groupby(IMAGE_KEYS+['correct_numeric'],observed=True)[metric].mean().unstack()
    wide=wide.dropna(subset=[0,1]).reset_index(); wide['difference_s']=wide[0]-wide[1]
    for dataset,g in wide.groupby('dataset',observed=True):
        draws=[]; weights=[]
        for _,h in g.groupby(['condition_normalized','category'],observed=True):
            x=h.difference_s.to_numpy(); draws.append(x[rng.integers(len(x),size=(B,len(x)))].mean(1)); weights.append(len(x))
        lo,hi=interval(np.average(draws,axis=0,weights=weights))
        rt_effects.append(dict(dataset=dataset,metric=metric,mixed_images=len(g),mean_difference_s=g.difference_s.mean(),ci_low_s=lo,ci_high_s=hi))
stat_rt_effect_df=pd.DataFrame(rt_effects); stat_tables['121_image_controlled_rt_effect']=stat_rt_effect_df

# Partial Pearson: residualize both variables on full dataset-condition-category strata.
# Spearman sensitivity: rank first, then residualize. Descriptive, no naive p-values.
corr=[]
metrics=['image_median_rt','image_median_rt_no_outliers','normalized_image_entropy','pairwise_agreement']
for dataset,g in [('Overall',bench)]+list(bench.groupby('dataset',observed=True)):
    for metric in metrics:
        h=g[K+['difficulty_score',metric]].dropna().copy(); cols=['difficulty_score',metric]
        raw=calculate_sat_correlation(h[cols[0]],h[cols[1]])
        for method in ['pearson','rank_residual']:
            z=h.copy()
            if method=='rank_residual': z[cols]=z[cols].rank()
            residual=z[cols]-z.groupby(K,observed=True)[cols].transform('mean')
            r=calculate_sat_correlation(residual[cols[0]],residual[cols[1]])['pearson_r']
            corr.append(dict(dataset=dataset,metric=metric,method=method,n=len(h),raw_pearson=raw['pearson_r'],raw_spearman=raw['spearman_rho'],partial_r=r,shared_response_measure=metric in ['normalized_image_entropy','pairwise_agreement']))
stat_correlation_df=pd.DataFrame(corr); stat_tables['122_partial_correlations']=stat_correlation_df
# Assumption and sensitivity diagnostics, not automatic normality-test gating.
diag=[]
for dataset,g in bench.groupby('dataset',observed=True):
    h=t[t.dataset.eq(dataset)]
    diag.append(dict(dataset=dataset,images=len(g),raters=h.subj.nunique(),source_duplicates=int(g.source_id.duplicated().sum()),min_stratum_images=int(g.groupby(K,observed=True).size().min()),max_stratum_images=int(g.groupby(K,observed=True).size().max()),accuracy_unique_values=g.human_accuracy.nunique(),rt_missing=int(h.rt_missing.sum()),rt_outliers=int(h.rt_outlier.sum()),max_abs_loo_pp=stat_loo_df.loc[stat_loo_df.dataset.eq(dataset),'difference_pp'].abs().max()))
stat_assumptions_df=pd.DataFrame(diag); stat_tables['123_statistical_assumptions']=stat_assumptions_df
# Chance comparison: conditional bootstrap interval relative to 1/16, not binomial trial test.
stat_chance_df=stat_accuracy_ci_df[stat_accuracy_ci_df.level.isin(['overall','dataset','condition'])].copy()
for c in ['accuracy','ci_low','ci_high']: stat_chance_df[c+'_above_chance_pp']=100*(stat_chance_df[c]-1/16)
stat_tables['124_chance_comparison']=stat_chance_df
stat_summary_df=stat_contrasts_df.groupby('family',observed=True).agg(comparisons=('comparison','size'),tested=('p_value','count'),family_holm_below_05=('p_holm',lambda x:(x<.05).sum()),global_holm_below_05=('p_holm_global',lambda x:(x<.05).sum()),median_absolute_effect_pp=('difference_pp',lambda x:x.abs().median())).reset_index()
stat_tables['125_statistical_summary']=stat_summary_df
assert len(stat_accuracy_ci_df.query("level == 'condition'"))==41
assert len(stat_accuracy_ci_df.query("level == 'condition_category'"))==656
assert len(stat_contrasts_df.query("family == 'category'"))==6*120
assert stat_accuracy_ci_df[['ci_low','ci_high']].apply(lambda x:x.between(0,1)).all().all()
assert stat_contrasts_df.p_holm.dropna().between(0,1).all()
assert len(stat_loo_df)==164

def stat_plot(fig,name):
    save_figure(fig,name); stat_figures.append(name)

# 96: condition accuracy intervals
fig,axes=plt.subplots(2,3,figsize=(18,9),sharey=True)
for ax,d in zip(axes.flat,DATASET_ORDER):
    g=stat_accuracy_ci_df.query("level == 'condition' and dataset == @d").set_index('condition_normalized').reindex(CONDITION_ORDER[d]); x=np.arange(len(g))
    ax.plot(x,100*g.accuracy,'o-',color=DATASET_COLORS[d]); ax.fill_between(x,100*g.ci_low,100*g.ci_high,alpha=.2,color=DATASET_COLORS[d]); ax.axhline(6.25,ls='--',color='gray'); ax.set_xticks(x,g.index); ax.set_title(DATASET_LABELS[d]); ax.set_ylim(0,100); ax.set_ylabel('Accuracy (%)')
stat_plot(fig,'96_condition_bootstrap_intervals')
# 97: reference-to-final effects
fig,ax=plt.subplots(figsize=(10,5)); g=pd.DataFrame([stat_contrasts_df.query("family == 'condition' and dataset == @d and reference == @a and target == @b").iloc[0] for d in DATASET_ORDER for a,b in [(CONDITION_ORDER[d][0],CONDITION_ORDER[d][-1])]])
y=np.arange(len(g)); ax.hlines(y,g.ci_low_pp,g.ci_high_pp); ax.scatter(g.difference_pp,y); ax.set_yticks(y,g.dataset.map(DATASET_LABELS)); ax.axvline(0,color='gray'); ax.set_xlabel('Final − reference accuracy (pp)'); ax.set_title('Category-standardized effects and 95% bootstrap intervals'); stat_plot(fig,'97_reference_final_effects')
# 98: participant sensitivity
fig,ax=plt.subplots(figsize=(12,5)); sns.boxplot(data=stat_loo_df,x='dataset',y='difference_pp',order=DATASET_ORDER,ax=ax); ax.axhline(0,color='gray'); ax.tick_params(axis='x',rotation=20); ax.set_ylabel('Leave-one-out difference (pp)'); stat_plot(fig,'98_participant_sensitivity')
# 99: RT sensitivity
fig,ax=plt.subplots(figsize=(11,5)); sns.barplot(data=stat_rt_effect_df,x='dataset',y='mean_difference_s',hue='metric',errorbar=None,ax=ax); ax.axhline(0,color='gray'); ax.tick_params(axis='x',rotation=20); ax.set_ylabel('Incorrect − correct RT (s)'); stat_plot(fig,'99_image_controlled_rt')
# 100: partial correlations
fig,ax=plt.subplots(figsize=(10,6)); g=stat_correlation_df.query("method == 'pearson'").pivot(index='dataset',columns='metric',values='partial_r'); sns.heatmap(g,annot=True,fmt='.2f',center=0,vmin=-1,vmax=1,cmap='vlag',ax=ax); ax.set_title('Within-stratum partial correlations'); stat_plot(fig,'100_partial_correlations')
# 101: category effect magnitudes
fig,ax=plt.subplots(figsize=(11,5)); g=stat_contrasts_df.query("family == 'category'").copy(); g['absolute_effect_pp']=g.difference_pp.abs(); sns.boxplot(data=g,x='dataset',y='absolute_effect_pp',order=DATASET_ORDER,ax=ax); ax.tick_params(axis='x',rotation=20); ax.set_ylabel('Absolute accuracy difference (pp)'); stat_plot(fig,'101_category_effect_sizes')
for name,frame in stat_tables.items(): save_table(frame,name)
paths=[EDA_TABLES_DIR/f'{n}.csv' for n in stat_tables]+[EDA_FIGURES_DIR/f'{n}.{ext}' for n in stat_figures for ext in ['png','svg']]
assert all(p.is_file() and p.stat().st_size>0 for p in paths)
print('STATISTICAL EDA — conditional on observed participants; exploratory inference')
display(stat_assumptions_df,stat_summary_df,stat_rt_effect_df)
print(f'Bootstrap/permutation repetitions: {B}; tables: {len(stat_tables)}; figures: {len(stat_figures)}; files: {len(paths)}')
print('BAŞARILI: İstatistiksel EDA tamamlandı.')
