# -*- coding: utf-8 -*-
# Sequential notebook stage; execute through run_pipeline.py.

# %% Original notebook cell 141
# VISUALLIMIT — EDA Final Summary & Validation
from pathlib import Path
from datetime import datetime, timezone
import json
import shutil
import hashlib
import xml.etree.ElementTree as ET
from PIL import Image

EDA_ARCHIVE_DIR = EDA_DIR / 'archive' / 'obsolete_revisions'
bench_final = human_benchmark_df.copy()
keys = ['dataset','source_id','condition_normalized','category']
assert len(bench_final) == len(image_metadata_df) == 7360
assert len(human_trials_df) == len(matched_experiments_df) == 29440
assert not bench_final.duplicated(keys).any()
assert bench_final.human_trials.eq(4).all()
assert bench_final.correct_responses.sum() == human_trials_df.is_correct.sum() == 17069
assert np.allclose(bench_final.human_accuracy, bench_final.correct_responses / bench_final.human_trials)
assert image_metadata_df.is_valid.all()
assert len(bench_final[keys].merge(image_metadata_df[keys], on=keys, validate='one_to_one')) == len(bench_final)
assert len(stat_contrasts_df) == 799
assert len(stat_loo_df) == 164
assert len(difficulty_distribution_shift_df) == sum(len(v)-1 for v in CONDITION_ORDER.values())*len(CATEGORY_ORDER)

# Consolidate existing estimates; no new inferential tests.
rows=[]
for d in DATASET_ORDER:
    g=bench_final.loc[bench_final.dataset.eq(d)]
    t=participant_df.loc[participant_df.dataset.eq(d)]
    ci=stat_accuracy_ci_df.query("level == 'dataset' and dataset == @d").iloc[0]
    a,b=CONDITION_ORDER[d][0],CONDITION_ORDER[d][-1]
    effect=stat_contrasts_df.query("family == 'condition' and dataset == @d and reference == @a and target == @b").iloc[0]
    rt=stat_rt_effect_df.query("dataset == @d and metric == 'rt_clean'").iloc[0]
    rows.append(dict(dataset=d,images=len(g),trials=int(g.human_trials.sum()),categories=g.category.nunique(),conditions=g.condition_normalized.nunique(),participant_labels=t.subj.nunique(),accuracy_pct=100*g.human_accuracy.mean(),ci_low_pct=100*ci.ci_low,ci_high_pct=100*ci.ci_high,reference_condition=a,final_condition=b,reference_accuracy_pct=100*g.loc[g.condition_normalized.eq(a),'human_accuracy'].mean(),final_accuracy_pct=100*g.loc[g.condition_normalized.eq(b),'human_accuracy'].mean(),final_minus_reference_pp=effect.difference_pp,effect_ci_low_pp=effect.ci_low_pp,effect_ci_high_pp=effect.ci_high_pp,cliffs_delta=effect.cliffs_delta,p_holm_family=effect.p_holm,p_holm_global=effect.p_holm_global,mean_difficulty_pct=100*g.difficulty_score.mean(),all_correct_pct=100*g.all_correct.mean(),all_failed_pct=100*g.all_failed.mean(),unanimous_wrong_images=int(g.unanimous_wrong.sum()),mean_entropy=g.normalized_image_entropy.mean(),agreement_pct=100*g.pairwise_agreement.mean(),median_rt_s=t.rt_clean.median(),missing_rt=int(t.rt_missing.sum()),mixed_image_rt_difference_ms=1000*rt.mean_difference_s,rt_ci_low_ms=1000*rt.ci_low_s,rt_ci_high_ms=1000*rt.ci_high_s,max_condition_loo_change_pp=stat_loo_df.loc[stat_loo_df.dataset.eq(d),'difference_pp'].abs().max()))
eda_final_dataset_df=pd.DataFrame(rows)
assert eda_final_dataset_df.images.sum()==len(bench_final)
assert eda_final_dataset_df.trials.sum()==len(human_trials_df)
assert eda_final_dataset_df.conditions.sum()==41
ci=stat_accuracy_ci_df.query("level == 'overall'").iloc[0]
eda_final_overall_df=pd.DataFrame([dict(datasets=len(DATASET_ORDER),images=len(bench_final),trials=len(human_trials_df),correct=int(bench_final.correct_responses.sum()),incorrect=int(len(human_trials_df)-bench_final.correct_responses.sum()),accuracy_pct=100*bench_final.human_accuracy.mean(),ci_low_pct=100*ci.ci_low,ci_high_pct=100*ci.ci_high,mean_difficulty_pct=100*bench_final.difficulty_score.mean(),all_correct_images=int(bench_final.all_correct.sum()),all_failed_images=int(bench_final.all_failed.sum()),unanimous_wrong_images=int(bench_final.unanimous_wrong.sum()),agreement_pct=100*bench_final.pairwise_agreement.mean(),missing_rt=int(participant_df.rt_missing.sum()),participant_dataset_units=participant_df.groupby(['dataset','subj'],observed=True).ngroups)])
eda_final_findings_df=pd.DataFrame([
('Human recognition','Observed accuracy and image-bootstrap intervals','Supported for observed stimuli and raters','126_final_dataset_summary; 127_final_overall_summary'),
('Distortion sensitivity','Reference versus final accuracy, condition-family Holm tests','Exploratory association; not paired images','118_statistical_contrasts'),
('Category resilience','Category accuracy and rank-based AUC','Descriptive; no physical severity equivalence','21_category_robustness; 105_category_image_robustness'),
('Response time','Incorrect minus correct RT on mixed-outcome images','Conditional on observed raters and eligible images','121_image_controlled_rt_effect'),
('Human–AI comparison','Model predictions not yet available','Pending','Future model evaluation'),
('Psychometric thresholds and optimization','Not yet estimated','Pending','Future psychometric and spectral analysis')],columns=['research_area','evidence','status','source_tables'])
eda_limitations_df=pd.DataFrame([
('Participants','Four labels per dataset; cross-dataset identity unknown; no population-level inference.'),
('Bootstrap','Image resampling within design strata; observed raters held fixed.'),
('Source pairing','No repeated source within a dataset across conditions; no paired image degradation inference.'),
('Cross-dataset overlap','Shared source IDs must be grouped for future train/validation/test splitting.'),
('Severity','Normalized condition rank is ordinal, not a common physical severity scale.'),
('Power equalisation','Two conditions; binary comparison, no multi-level psychometric curve.'),
('Multiple tests','Exploratory family and global Holm results differ; 2000 permutations limit p-value resolution.'),
('Reaction time','Missing RT excluded from RT analyses, not accuracy; outlier sensitivity retained.'),
('Derived measures','Accuracy, agreement and entropy share response data; correlations are not independent evidence.'),
('Stimulus matching','Metadata matching does not establish pixel identity of human and model stimuli.'),
('Future models','Official ImageNet-to-16-category mapping and held-out source splits required; no AI conclusions yet.')],columns=['topic','limitation'])

# Archive only explicitly known obsolete names; never delete arbitrary files.
obsolete_tables=['104_source_robustness','105_source_robustness_summary','106_image_difficulty_transitions','107_difficulty_transition_summary','108_difficulty_transition_matrix','109_reference_final_image_difficulty','116_source_gallery_manifest']
obsolete_figures=['87_source_image_robustness','88_difficulty_transition_matrices','89_difficulty_transition_direction','90_reference_final_difficulty','95_source_image_degradation_gallery']
archive_rows=[]
for folder,names,extensions in [(EDA_TABLES_DIR,obsolete_tables,['csv']),(EDA_FIGURES_DIR,obsolete_figures,['png','svg'])]:
    for name in names:
        for ext in extensions:
            p=folder/f'{name}.{ext}'
            if not p.is_file(): continue
            dest=EDA_ARCHIVE_DIR/folder.name/p.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): dest=dest.with_name(f'{dest.stem}_{datetime.now(timezone.utc):%Y%m%d%H%M%S%f}{dest.suffix}')
            shutil.move(str(p),str(dest))
            archive_rows.append(dict(original=str(p),archived=str(dest)))
eda_archive_log_df=pd.DataFrame(archive_rows,columns=['original','archived'])

# Exact expected output names from cells 30–40 (generated from notebook source).
expected_tables = ['00_eda_overview', '01_dataset_distribution', '02_category_distribution', '03_dataset_category_matrix', '04_condition_distribution', '05_trials_per_image', '06_class_balance', '07_overall_human_performance', '08_human_dataset_performance', '09_accuracy_metrics', '10_dataset_performance_ranking', '11_image_accuracy_distribution', '12_condition_mapping', '13_human_condition_performance', '14_normalized_human_performance', '15_condition_transitions', '16_human_robustness_summary', '17_power_equalisation_comparison', '18_category_performance', '19_dataset_category_performance', '20_condition_category_performance', '21_category_robustness', '22_category_robustness_ranking', '23_category_robustness_extremes', '24_power_equalisation_categories', '25_rt_quality_report', '26_rt_outlier_report', '34_rt_sensitivity_analysis', '35_rt_trial_level_analysis', '36_sat_missing_rt_response', '37_sat_missing_rt_summary', '38_sat_trial_correlations', '39_sat_rt_deciles', '40_sat_dataset_deciles', '41_sat_condition_performance', '42_sat_condition_correlations', '43_sat_category_performance', '44_sat_category_correlation', '45_sat_participant_correlations', '46_sat_within_participant', '47_sat_sensitivity', '48_participant_structure', '50_participant_condition_performance', '54_participant_robustness', '55_participant_variability', '56_participant_condition_variability', '57_image_agreement_structure', '58_participant_fleiss_agreement', '59_condition_fleiss_agreement', '60_agreement_sensitivity', '61_participant_pairwise_agreement', '62_participant_trial_blocks', '63_dataset_trial_blocks', '64_trial_block_condition_distribution', '65_participant_order_effects'] + list(saved_tables) + list(difficulty_tables) + list(stat_tables)
expected_figures = ['01_dataset_distribution', '02_category_distribution', '03_dataset_category_heatmap', '04_condition_distribution', '05_trials_per_image', '06_overall_human_accuracy', '07_human_dataset_accuracy', '08_micro_macro_accuracy', '09_human_performance_ranking', '10_image_accuracy_distribution', '11_correct_incorrect_responses', '12_human_condition_curves', '13_reference_accuracy_loss', '14_normalized_human_performance', '15_condition_transitions', '16_reference_final_comparison', '17_power_equalisation_comparison', '18_category_accuracy', '19_dataset_category_heatmap', '20_condition_category_heatmaps', '21_category_robustness_heatmap', '22_category_robustness_ranking', '23_category_sensitivity_heatmap', '24_power_equalisation_categories', '25_rt_distribution', '26_rt_dataset_boxplot', '27_rt_condition_curves', '28_rt_category_comparison', '29_rt_correct_incorrect', '30_rt_dataset_response', '31_rt_missing_invalid', '32_rt_outlier_rates', '33_rt_sensitivity', '34_sat_overall_curve', '35_sat_dataset_curves', '36_sat_correlations', '37_sat_condition_trajectories', '38_sat_category_scatter', '39_sat_participant_correlations', '40_sat_within_participant', '41_sat_sensitivity', '42_sat_missing_responses', '43_participant_accuracy', '44_participant_reaction_time', '45_participant_condition_curves', '46_participant_auc', '47_participant_category_heatmap', '48_participant_variability', '49_fleiss_agreement', '50_condition_agreement', '51_pairwise_agreement', '52_session_accuracy', '53_session_reaction_time', '54_session_order_effects', '55_participant_power_equalisation', '56_agreement_sensitivity'] + list(saved_figures) + list(difficulty_figures) + list(stat_figures)
# Earlier cells also export tables through loops.
expected_tables += ['27_rt_overall_statistics','28_rt_dataset_statistics','29_rt_condition_statistics','30_rt_category_statistics','31_rt_response_statistics','32_rt_dataset_response_statistics','33_rt_condition_response_statistics','49_participant_performance','51_participant_category_performance','52_participant_session_performance','53_participant_condition_category']
assert len(set(expected_tables)) == 126
assert len(set(expected_figures)) == 106  # 101 numbered figures plus five extra dataset panels

final_tables={'126_final_dataset_summary':eda_final_dataset_df,'127_final_overall_summary':eda_final_overall_df,'128_research_findings':eda_final_findings_df,'129_research_limitations':eda_limitations_df,'130_archive_log':eda_archive_log_df,'131_final_statistical_summary':stat_summary_df}
for name,frame in final_tables.items(): save_table(frame,name)
fig,axes=plt.subplots(2,2,figsize=(16,10)); x=np.arange(len(DATASET_ORDER)); g=eda_final_dataset_df; labels=[DATASET_LABELS[d] for d in DATASET_ORDER]; colors=[DATASET_COLORS[d] for d in DATASET_ORDER]
ax=axes[0,0]; ax.bar(x,g.accuracy_pct,color=colors); ax.vlines(x,g.ci_low_pct,g.ci_high_pct,color='black'); ax.axhline(6.25,ls='--',color='gray'); ax.set_ylim(0,100); ax.set_title('Human accuracy — conditional 95% CI'); ax.set_ylabel('%')
ax=axes[0,1]; ax.bar(x-.18,g.reference_accuracy_pct,.36,label='Reference'); ax.bar(x+.18,g.final_accuracy_pct,.36,label='Final'); ax.legend(); ax.set_ylim(0,100); ax.set_title('Reference and final condition'); ax.set_ylabel('%')
ax=axes[1,0]; ax.bar(x,g.all_failed_pct,color=colors); ax.set_title('Images with zero correct responses'); ax.set_ylabel('%')
ax=axes[1,1]; ax.bar(x,g.mixed_image_rt_difference_ms,color=colors); ax.vlines(x,g.rt_ci_low_ms,g.rt_ci_high_ms,color='black'); ax.axhline(0,color='gray'); ax.set_title('Incorrect minus correct RT — mixed images'); ax.set_ylabel('ms')
for ax in axes.flat: ax.set_xticks(x,labels,rotation=25,ha='right')
fig.suptitle('VisualLimit | Human EDA summary',fontsize=19,fontweight='bold'); save_figure(fig,'102_final_eda_dashboard')

# Validate exact expected files, including readable CSV headers and image formats.
expected_tables += list(final_tables)
expected_figures += ['102_final_eda_dashboard']
expected_paths=[EDA_TABLES_DIR/f'{n}.csv' for n in sorted(set(expected_tables))]+[EDA_FIGURES_DIR/f'{n}.{ext}' for n in sorted(set(expected_figures)) for ext in ['png','svg']]
manifest=[]
for p in expected_paths:
    status='OK'; row_count=None; digest=None
    try:
        if not p.is_file() or p.stat().st_size==0: raise ValueError('Missing or empty file')
        if p.suffix=='.csv':
            frame=pd.read_csv(p); row_count=len(frame)
            if not len(frame) and p.stem!='130_archive_log': raise ValueError('Empty table')
        elif p.suffix=='.png':
            with Image.open(p) as im: im.verify()
        else:
            if not ET.parse(p).getroot().tag.endswith('svg'): raise ValueError('Invalid SVG')
        with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    except Exception as e: status=f'FAILED: {e}'
    manifest.append(dict(path=str(p.relative_to(EDA_DIR)),format=p.suffix[1:],bytes=p.stat().st_size if p.is_file() else 0,rows=row_count,sha256=digest,status=status))
eda_manifest_df=pd.DataFrame(manifest)
save_table(eda_manifest_df,'132_eda_manifest')
# Unexpected files are reported, not deleted or counted as validated outputs.
known=set(expected_paths)|{EDA_TABLES_DIR/'132_eda_manifest.csv',EDA_TABLES_DIR/'133_unclassified_outputs.csv',EDA_DIR/'eda_readiness.json'}
unknown=[str(p.relative_to(EDA_DIR)) for folder in [EDA_TABLES_DIR,EDA_FIGURES_DIR] for p in folder.iterdir() if p.is_file() and p not in known]
save_table(pd.DataFrame({'path':unknown}),'133_unclassified_outputs')
# Validate saved benchmark against current keys and correct counts (not image bytes again).
saved_bench=pd.read_csv(EDA_TABLES_DIR/'114_human_image_benchmark.csv',dtype={'condition_normalized':str})
check=bench_final[keys+['correct_responses']].merge(saved_bench[keys+['correct_responses']],on=keys,validate='one_to_one',suffixes=('_memory','_disk'))
benchmark_ok=len(check)==len(saved_bench)==len(bench_final) and check.correct_responses_memory.eq(check.correct_responses_disk).all()
ready=bool(eda_manifest_df.status.eq('OK').all() and benchmark_ok)
eda_readiness={'eda_ready':ready,'validated_tables':int((eda_manifest_df.format.eq('csv')&eda_manifest_df.status.eq('OK')).sum()),'validated_graphic_files':int((eda_manifest_df.format.isin(['png','svg'])&eda_manifest_df.status.eq('OK')).sum()),'failed_files':int(eda_manifest_df.status.ne('OK').sum()),'archived_this_run':len(archive_rows),'unclassified_files':len(unknown),'benchmark_valid':bool(benchmark_ok),'next_phase':'Image processing and spectral feature extraction','manifest_scope':'Expected analytical outputs; manifest, unclassified list and readiness JSON are administrative files.'}
(EDA_DIR/'eda_readiness.json').write_text(json.dumps(eda_readiness,indent=2),encoding='utf-8')
display(eda_final_overall_df,eda_final_dataset_df,stat_summary_df,eda_limitations_df)
print(json.dumps(eda_readiness,indent=2))
if not ready: display(eda_manifest_df.loc[eda_manifest_df.status.ne('OK')]); raise RuntimeError('EDA validation failed; inspect manifest before proceeding.')
print('BAŞARILI: EDA tamamlandı. Görüntü işleme aşamasına hazır.')
