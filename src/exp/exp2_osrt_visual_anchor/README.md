# E2: historical OSRT plus FGv2 visual anchor only

Research objective: measure whether FGv2 visual anchor without any text floor improves target-caption similarity/ASR over historical OSRT minus Local OT (E1), on fixed FOA pairs0000-0019. E1 frozen source is not modified.

Global and OSRT paths preserve E1 exactly: one historical LLaVA caption/source and target, fusion .6 image/.4 text, five scales(.25,.5,1,2,4) gains(.5,1.5), full5 forwards updating historical model weights and cropped5 forwards supplying G/O gradients, beta1, alpha1, epsilon16, zero momentum, delta-only clamp. No OT/kmeans.

FG adds SEPARATE five mild full-frame adv views and paired target transforms. These do not replace or modify historical G/O full-history forwards or crop gradient forwards. Four extra target view passes/model/step plus cached identity, five extra adv passes/model/step. Total adv forward views15: historical10 plus FG5. This experiment adds the whole visual-anchor mechanism, not only a scalar coefficient.

FG uses an additional pinned independent five-caption LLaVA bank SHA77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa ONLY for queries. Historical singleton G/O bank is unchanged. Query extraction has pinned spaCy3.8.7 / en_core_web_sm3.8.0; models/parser weights are loaded only inside MoLab. Target PNGSHA links both banks.

Visual hidden H is normalized concat of individually normalized mid and final patches. Text query projected cosine selects target patches using standardized top-quarter attention(temp.5,std floor.02,uniform fallback). Pooled hidden seed reads target and adv by the same seed-to-hidden attention. Loss perquery is ONLY clamped cosine distance 1-dot(readout_adv,readout_target). Target seeds/references detach. No global floor, local floor, deficit, score margin or ranking term is computed. The original capped detached deficit reweighting now uses anchor distance alone, balanced by active full/entity/relation families.

FG loss averages queries and3 models x5 FGviews. Only conflicting FG component along G is removed; G/O stay unchanged. Lambda uses EMA.9,targetnormratio.35,instantaneouscap.5G,max10 andnearzero guard. Update gG+gO+lambda*projectedFG. Full trace logs scalaranchor,allFGqueries/weights/attentionstats,gradientnorms/projection/accounting/counterfactual update. This is not guaranteed to improve VLM scores.

CLI:

    python attack.py --molab --allow-downloads --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --fg-caption-bank /marimo/osrt_fg_caption_bank.json --output-dir /marimo/osrt_ablation/e2_smoke --pairs 0 1 --steps 5
    python verify_run.py --output-dir /marimo/osrt_ablation/e2_smoke --pairs 0 1 --steps 5 --summary /marimo/osrt_ablation/e2_smoke_verification.json

Actual MoLab smoke must pass status passed/true exit0 before production20x300. No pretrained local operations. CPUfixtures cover targetselfmatch/detach, separate5pairedFGviews, activeboundedFG and disabledFG exactE1 parity. Independent reviewer confirms3step arithmetic-runner PNG and G/O logs bitidentical when FG disabled. CPU contracts are not attack-effectiveness evidence.

Evaluation frozen Qwen3-VL,InternVL,fullGPT5 and gpt4o-mini judge; eachVLM ownclean-target reference, exactidentity cache reuse only. Historical LocalOT images reused, no duplicate BOT attack.
