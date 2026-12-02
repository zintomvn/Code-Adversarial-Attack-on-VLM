# One Attack to Fool Them All: Highly Transferable Black-Box Adversarial Attacks on Frontier MLLMs

**Authors:** Sen Nie, Jie Zhang, Zhongqi Wang, Shiguang Shan, Xilin Chen

**Affiliation:** Institute of Computing Technology, Chinese Academy of Sciences; University of Chinese Academy of Sciences

**Original paper:** arXiv:2609.33833v1 · https://arxiv.org/abs/2609.33833


> **Chú thích chuyển đổi:** Văn bản giữ nguyên tiếng Anh. Các hình, bảng lớn và thuật toán được chèn dưới dạng ảnh cắt trực tiếp từ PDF để tránh sai lệch định dạng. Một số công thức toán học được giữ ở dạng trích xuất gần đúng; đối chiếu PDF gốc khi cần ký hiệu chính xác.


<!-- Source PDF: page 1/25 -->


## Abstract

Adversarial attacks have long posed a fundamental threat to machine learning systems. As multimodal large language models (MLLMs) rapidly evolve and become widely deployed, assessing their vulnerability to such attacks is essential for their safe use. In this work, we investigate whether a single adversarial image can consistently mislead diverse frontier MLLMs in black-box settings. We propose O-Attack, a highly transferable black-box attack framework. This framework builds on our insight that surrogate models contain a broad, high-level, cross-modally aligned semantic space. This space extends beyond final-layer outputs and provides multiple semantically consistent representations that remain underexploited by existing attacks. Within this space, O-Attack anchors aligned representations, progressively broadens semantic conditions, and optimizes perturbations through semantic consensus to promote consistent target alignment. By fully exploiting this space with the same surrogate models as M-Attack, O-Attack raises attack success rates on GPT-5.4 (29.1% →77.2%), Claude-4.6 (42.8% →81.6%), and Gemini-3.1 (38.2% →80.9%). Extensive experiments across 24 MLLMs show that O-Attack outperforms six state-of-the-art methods in black-box transferability, with consistent effectiveness across prompts and improved efficiency and imperceptibility. This work exposes the practical safety risks posed by black-box adversarial attacks against frontier MLLMs, underscoring the need for more rigorous robustness evaluation and more effective defenses.


Project page: https://summu77.github.io/O-Attack/ Code: https://github.com/Summu77/O-Attack


**Index Terms:** Black-box adversarial attacks, adversarial transferability, cross-modal alignment, multimodal large language models.


![Figure 1 — attack success rates across 10 frontier MLLMs](O-Attack_assets/page_01_visual_01.png)

*Figure 1 — attack success rates across 10 frontier MLLMs (PDF, tr. 1).*


## 1 INTRODUCTION

MULTIMODAL large language models (MLLMs) have become foundational to modern artificial intelligence (AI) systems [3]–[5]. Their capacity to process diverse modalities jointly and reason across them enables complex multimodal understanding [6], supports domain-specific analysis [7], and underpins general-purpose agent systems [8]. This progress is driven by continued advances in proprietary models—including GPT-5.4 [9], Claude-4.6 [10], and Gemini-


3.1 [11]—alongside a rapidly maturing open-weight ecosystem exemplified by Qwen3.5 [12], GLM 4.6v [13], and Kimi K2.5 [14]. As MLLMs become increasingly embedded in everyday applications, industrial systems, and safety-critical systems, ensuring their reliability is essential for trustworthy deployment. Among the threats to this reliability, adversarial attacks constitute a well-established paradigm: attackers add carefully crafted, human-imperceptible perturbations [15], [16] to clean inputs, thereby manipulating MLLMs into producing attacker-specified erroneous outputs or exhibiting unsafe behaviors [17]–[24]. Such attacks can be highly effective in white-box settings [25], [26], where model parameters and gradients are fully accessible, but their effectiveness often declines substantially when transferred to unseen models in black-box settings [27], [28]. This limitation is particularly consequential in today’s MLLM ecosystem, which spans heterogeneous model families, evolves through frequent version updates, and includes widely deployed proprietary frontier models accessible only through black-box interfaces. An attack optimized in a white-box setting on a small set of models may therefore generalize poorly to newly released or architecturally distinct targets, potentially leading to a substantial underestimation of real-world adversarial risk. These observations motivate a central question: can we develop a highly transferable adversarial attack that achieves consistently high attack success rates against black-box MLLMs across diverse model families and their latest frontier versions? Recent black-box transfer attacks on MLLMs have taken initial steps in this direction. A common paradigm [1], [2], [29]–[33] uses widely available open-source visual encoders, such as CLIP, as surrogate models and formulates adversarial optimization as aligning an adversarial source image with a target image and target text in the surrogate representation


<!-- Source PDF: page 2/25 -->


![Figure 2 — adversarial example across models and prompts](O-Attack_assets/page_02_visual_01.png)

*Figure 2 — adversarial example across models and prompts (PDF, tr. 2).*


space. Building on this formulation, strategies such as data augmentation and multi-surrogate ensembling encourage perturbations to capture more generalizable semantic directions rather than overfit to semantic biases specific to an individual surrogate, thereby facilitating transfer to black-box models. Despite some success, their transferability to frontier commercial MLLMs remains limited, as illustrated by M-Attack [1] and FOA-Attack [2] in Figure 1. Revisiting existing methods, we observe that they typically formulate their attack objectives using final-layer features, a natural choice for exploiting cross-modal semantics because cross-modal alignment is primarily learned at the final output stage of surrogate models. However, relying solely on this finallayer alignment may favor surrogate-specific solutions that generalize poorly to unseen MLLMs. Overall, this narrow focus on final-layer surrogate features motivates us to explore the broader cross-modal semantic space within surrogate models to improve black-box transferability. To investigate this underexplored space, we use Centered Kernel Alignment (CKA) [34], [35] to compare representational geometries across layers, modalities, and models in representative CLIP surrogates and victim MLLMs. Our analysis reveals stable intra-modal geometry within each surrogate encoder and cross-modal alignment spanning a contiguous block of late visual and textual layers. Within this block, some non-final visual–textual layer pairs exhibit alignment comparable to or stronger than the final-layer pair; certain non-final surrogate–victim visual layer pairs also show higher representational similarity than their finallayer counterparts. Together, these observations indicate a broad, high-level, cross-modally aligned semantic space that remains underexploited by existing attacks. This space offers multiple semantically consistent representations for adversarial optimization, providing a basis for reducing reliance on the final-layer outputs of surrogate models. This finding also differs from prior efforts to improve transferability by aggregating all layers within a single modality [36], [37], as it reveals a subset of late visual and textual layers aligned in a shared high-level semantic space. Motivated by these insights, we propose O-Attack, a black-box attack framework that fully exploits this broad, high-level, cross-modally aligned semantic space to generate highly transferable adversarial examples. O-Attack consists of three stages. First, Cross-Modal Semantic Space Anchoring


(CSA) uses CKA-based semantic trajectory analysis to select stable late visual and textual layers, capturing the semantic space identified by our analysis. Second, Progressive Semantic Space Sampling (PSS) explores this space through stochastic surrogate states induced by progressively widening the sampling range of dropout probabilities, moving from stable target alignment to optimization over more diverse semantic conditions. Third, Semantic Consensus Optimization (SCO) averages target-alignment scores over anchor layers, then maximizes their mean while penalizing their variance across surrogate models and augmented semantic views, encouraging consistent use of the semantic signals identified beyond the final layer. Together, these stages systematically exploit this semantic space to achieve strong black-box transferability. As shown in Figure 1, with both methods using exactly the same surrogate models, O-Attack improves ASR over M-Attack on GPT-5.4 (29.1% →77.2%), Claude-4.6 (42.8% →81.6%), and Gemini-3.1 (38.2% →80.9%). Figure 2 illustrates the attack’s effectiveness across both models and prompts: a single adversarial image elicits responses aligned with the target scene from six frontier commercial MLLMs under varied prompts. Extensive experiments across 24 MLLMs validate the effectiveness of O-Attack, demonstrating consistently stronger black-box transferability than six state-of-the-art methods. Specifically, it improves average ASR over the strongest baseline by 11.6 and 10.2 percentage points on the 10 frontier commercial MLLMs and 14 widely used MLLMs, respectively. These gains are complemented by improved efficiency and imperceptibility: O-Attack can outperform state-of-theart baselines with fewer surrogate models, shorter generation time, and less perceptible perturbations. We further demonstrate a practical safety risk: O-Attack causes unsafe images to pass content moderation. Moreover, increasing model reasoning effort provides no reliable defense against the attack and can even amplify its effects. Together, these results establish O-Attack as a highly transferable attack effective across all frontier MLLMs, motivating more rigorous robustness evaluation and the development of effective defenses. Our main contributions are summarized as follows:


- We identify a broad, high-level, cross-modally aligned semantic space spanning late visual and textual layers in surrogate models, revealing an underexploited basis for adversarial transfer beyond final-layer outputs.


<!-- Source PDF: page 3/25 -->


- Inspired by these insights, we propose O-Attack, which integrates semantic space anchoring, progressive sampling, and semantic consensus optimization to exploit this space for highly transferable black-box attacks.


- We demonstrate superior black-box transfer across 24 MLLMs and diverse prompts, with improved efficiency and imperceptibility. These results expose practical safety risks and motivate stronger defenses for frontier MLLMs.


## 2 RELATED WORK


Multimodal Large Language Models. MLLMs have demonstrated strong capabilities in multimodal perception and reasoning [4], [38] and are increasingly deployed in everyday applications and safety-critical domains [39], [40]. An MLLM typically consists of several components, including visual and text encoders and an LLM, with modality-specific representations mapped into a shared embedding space [6], [41]–[43]. MLLMs vary considerably in their underlying LLMs, visual and text encoders, projection mechanisms, training strategies, and model scales [3]–[5]. This architectural diversity is evident in both open-weight models, such as Qwen 3.5 [12], Kimi K2.5 [14], GLM 4.6v [13], and MiMo V2.5 [44], and proprietary systems, such as GPT 5.4 [9], Claude 4.6 [10], Grok 4.1 [45], and Gemini 3.1 [11]. This heterogeneity poses a central challenge for adversarial evaluation: an attack designed for a specific model or model family may fail to transfer to the broader MLLM landscape. Despite their architectural differences, MLLMs share a fundamental paradigm: they integrate multimodal inputs into a unified semantic space to represent the world [46], [47]. This shared representational paradigm motivates us to investigate whether frontier MLLMs exhibit common vulnerabilities to adversarial attacks despite their architectural diversity. Black-Box Adversarial Attacks. Black-box adversarial attacks craft optimized, imperceptible perturbations that induce incorrect or attacker-specified predictions from a target model without access to its parameters or gradients [48], [49]. They are commonly categorized as query-based or transfer-based attacks. Query-based attacks generate adversarial examples through interactions with the target model. Representative methods either exploit confidence scores or logits, including ZOO [50], AutoZOOM [51], NES [52], Bandit Attack [53], SimBA [54], and Square Attack [55], or rely solely on hard-label predictions, including Boundary Attack [56], Sign-OPT [57], and HopSkipJumpAttack [58]. Transfer-based attacks instead optimize adversarial examples on accessible surrogate models and directly apply them to unseen target models by exploiting cross-model transferability. Early studies established this paradigm through surrogate ensembling [59], [60]. Subsequent methods improve transferability by stabilizing and diversifying the optimization trajectory, such as MI-FGSM [61], SI-NI-FGSM [62], and VMI-FGSM [63]; applying input transformations, including input diversity [64], translation invariance [65], and image admixture [66]; disrupting transferable intermediate representations through TAP [67], ILA [68], FIA [69], and NAA [70]; or modifying the surrogate’s gradient propagation using SGM [71] and LinBP [72]. Their limited reliance on target-model feedback makes transfer-based attacks a particularly practical and scalable black-box threat.


Transfer-Based Black-Box Attacks on MLLMs. Adversarial vulnerabilities have been extensively studied in models ranging from early vision systems to contemporary MLLMs [15], [16], [73]. Compared with white-box optimization [74]–[78], transfer-based black-box attacks more closely reflect real-world threat scenarios, in which attackers typically lack access to the target model’s parameters and gradients [37], [79]–[82]. Early transfer attacks [25], [29], [83], [84] optimize adversarial perturbations to align with target image or text embeddings in pretrained vision–language spaces. Recent studies have improved transferability through data augmentation, surrogate ensembling, more effective attack feature representations, and novel optimization strategies. Specifically, AttackBard [29], M-Attack [1], and X-Transfer [32] employ advanced augmentation and model-ensemble strategies, whereas M-Attack-V2 [85] further stabilizes croplevel optimization through multi-crop and auxiliary target alignment. V-Attack [31] reconsiders the choice of attack feature space by targeting value representations, while MPCAttack [33] further expands this representation space through ensembles of visual models trained under multiple learning paradigms. AnyAttack [30] learns a self-supervised adversarial noise generator from large-scale image–text data, and FOA-Attack [2] extends this approach with patch-tokenlevel optimal transport, whereas VCP-Attack [86] performs contrastive target alignment within dynamically constructed semantic subspaces. FRA-Attack [87] regularizes both feature alignment and surrogate gradients in the frequency domain. However, most existing methods confine cross-modal alignment between text and vision to the final layer of the surrogate model, thereby overlooking both the model’s layerwise semantic evolution trajectory and the broader cross-modal alignment signals available throughout its deeper layers. These limitations motivate our O-Attack, which leverages broader cross-modal alignment signals to provide richer optimization signals for transferable attacks.


## 3 INSIGHTS INTO THE CROSS-MODAL ALIGNMENT


Multimodal Large Language Models (MLLMs) encode visual and textual inputs into a shared multimodal space, enabling adversarial perturbations to be optimized by aligning a source image with both target image and text representations. As the standard cross-modal alignment is exclusively performed at the output stage during model pretraining, existing attacks usually instantiate this objective using the final-layer features of surrogate models. Despite its effectiveness in white-box settings, this formulation implicitly ties the perturbation to the surrogate model’s decision boundary. As a result, the generated adversarial examples may transfer when the target model shares a similar boundary structure, but their generalization can degrade substantially across different model families. Such a last-layer-centric view ignores the vast yet under-explored semantic space within the surrogate models, limiting the optimization and hindering the discovery of more robust, cross-model adversarial perturbations. To systematically analyze the broader, potentially exploitable cross-modal semantic space, we employ Centered Kernel Alignment (CKA) [34], [35] to compare the representational geometries across layers, modalities, and models. CKA compares the relational structures induced by the same


<!-- Source PDF: page 4/25 -->


![Figure 3 — cross-modal CKA analysis](O-Attack_assets/page_04_visual_01.png)

*Figure 3 — cross-modal CKA analysis (PDF, tr. 4).*


ordered set of samples and permits representations with different feature dimensions. Linear CKA is invariant to orthogonal transformations and isotropic rescaling of either representation. A higher CKA score indicates greater similarity between the underlying representational geometries. Given nonzero centered feature matrices Xi ∈Rn×di and Xj ∈Rn×dj whose rows correspond to the same n samples, their linear CKA similarity is defined as


![Equation (1) — linear CKA similarity](O-Attack_assets/page_04_visual_02.png)

*Equation (1) — linear CKA similarity (PDF, tr. 4).*


Building on this formulation, we randomly sample 1k image–caption pairs from COCO and extract layer-wise representations from each model. We consider two representative CLIP-based surrogate models [88], CLIP-B/16 and CLIP- G/14, together with two victim MLLMs, LLaVA-v1.6 [89] and InternVL-3.5 [90]. Specifically, for each model, we analyze representations from its final five layers with respect to three types of similarity: (i) intra-modal similarity across layers within each encoder; (ii) cross-modal similarity between the visual and text encoders; and (iii) cross-model similarity between the visual encoders of the surrogate and victim models. As shown in Figure 3, our CKA analysis yields several key findings:


- Layers nearest the final output can attain intra-modal CKA above 0.9, while similarity varies across depth and models. CLIP-G/14 exhibits a broader region of high similarity in this analysis, suggesting that high-level semantics may extend across more late layers.


- Cross-modal alignment is not confined to the final layer but spans a contiguous block of late visual and textual layers, where several non-final layer pairs exhibit comparable or higher CKA values (denoted by the bright orange regions) than those of the final-layer pairs.


- Surrogate–victim similarity is not maximized at the final layers. For example, the non-final late-layer pairs of CLIP- G/14 and InternVL-3.5 reach higher CKA values. This suggests that leveraging broader high-level semantics from the surrogate may contain more transferable signals.


Taken together, these observations suggest that, contrary to the common assumption that high-level cross-modal semantics are confined to the final layer, surrogate models preserve a stable cross-modal semantic space across their later layers. Fully exploiting this space can yield richer and more transferable optimization signals, thereby improving


adversarial transferability across diverse victim models. This finding motivates O-Attack, which explicitly leverages the high-level cross-modal semantics distributed across these layers. This design also differentiates O-Attack from prior single-modality attacks. Although such attacks can benefit from aggregating information across early and intermediate layers [36], [37], this strategy is poorly suited to cross-modal optimization. Cross-modal alignment has not yet formed in shallow layers; incorporating their representations therefore provides little useful guidance and instead introduces noise that impedes adversarial optimization. Building on these insights, we next present the design of our O-Attack.


## 4 METHODOLOGY


The insights in Section 3 motivate exploiting the broad, high-level, cross-modally aligned semantic space spanning late visual and textual layers of surrogate models. Optimizing over these layers alone, however, can still favor perturbations tied to fixed surrogate feature geometries. We therefore design O-Attack to sample diverse semantic conditions within this space and promote consistent target alignment. As illustrated in Figure 4, O-Attack comprises three stages. Stage I uses CKA trajectories to anchor a stable region of late visual and textual layers. Stage II explores stochastic surrogate representations by progressively increasing the upper bound of sampled dropout probabilities. Stage III optimizes perturbations using an expectation–variance objective over the resulting semantic conditions. We also adopt data augmentation and surrogate ensembling as standard strategies for improving attack transferability, following prior work [1], [2], [29], [30], [33], [85].


### 4.1 Preliminaries


We first formalize the targeted black-box attack setting. Given a source image xs ∈[0, 1]d, a target image xt ∈[0, 1]d, and an ℓ∞budget ϵ, we seek a perturbation δ with ∥δ∥∞≤ϵ that redirects unknown victim MLLMs toward the target image’s semantics. The returned adversarial image is xadv = Π[0,1]d(xs + δ), where Π denotes elementwise clipping; since xs ∈[0, 1]d, this also ensures ∥xadv −xs∥∞≤ϵ. We construct source and target caption banks, Cs = {ci s}N i=1 and Ct = {ci t}N i=1, containing N GPT-generated descriptions of each image. We optimize only on accessible surrogate models, indexed by M = {1,..., M}, without querying victim models during optimization [1], [2], [29], [30]. Each surrogate


<!-- Source PDF: page 5/25 -->


![Figure 4 — three-stage O-Attack framework](O-Attack_assets/page_05_visual_01.png)

*Figure 4 — three-stage O-Attack framework (PDF, tr. 5).*


m consists of a visual encoder fm and a text encoder gm with pretrained projections into a shared embedding space. All surrogate parameters remain frozen. Image inputs are expressed on the [0, 1] scale; encoder preprocessing includes resizing, pixel clipping, and normalization.


### 4.2 Cross-Modal Semantic Space Anchoring (CSA)


The cross-modal alignment observed in Section 3 motivates selecting late layers with stable representational geometry. For each surrogate m, let hv m,ℓ(x) ∈Rdv m be the visual CLS token after transformer block ℓ, and let ht m,ℓ(c) ∈Rdt m be the corresponding textual end-of-sequence (EOS) token. We use these unprojected representations for offline CKA analysis with dropout disabled. For each modality a ∈{v, t}, stack the token representations of na calibration inputs as rows of Ha m,ℓ∈Rna×da m. We compare each layer with the final block La m using the linear CKA from Section 3:


qa m,ℓ= CKA  ¯Ha m,ℓ, ¯Ha m,Lam


, ¯Ha m,ℓ=  Ina −1


na 1na1⊤ na


 Ha m,ℓ. (2)


Here, Ina is the identity matrix and 1na is the all-ones vector. CKA is evaluated on nonzero centered representations. The trajectories guide the offline choice of a contiguous late-layer anchor set Sa m = {ℓa m,..., La m}. Similarity thresholds used to identify this stable region can vary across encoders and surrogate models; the selected ranges remain fixed during optimization. This within-encoder diagnostic complements the cross-modal analysis in Section 3; it does not itself establish alignment between modalities. To place the selected representations in the surrogate’s shared embedding space, we apply the pretrained final LayerNorm and projection of the corresponding encoder:


za m,ℓ(u) = Norm P a m LNa m ha m,ℓ(u), a ∈{v, t}. (3)


Here, u is an image or caption, and Norm(w) = w/∥w∥2 for nonzero w. We assume the vectors normalized below are nonzero. Within each encoder, the same final LayerNorm and projection are applied to every anchor layer. Both modalities are projected into Rdm, so their inner products are well defined even when dv m ̸= dt m. The resulting feature sets Za m(u) = {za m,ℓ(u): ℓ∈Sa m} provide the representations used in the next two stages.


### 4.3 Progressive Semantic Space Sampling (PSS)


Optimizing only the deterministic anchor features may overfit the perturbation to a limited set of surrogate representations. PSS introduces stochastic variation by enabling dropout on attention weights and feed-forward outputs throughout both encoders [91]–[93], while retaining the anchor layers selected in Stage I. Let ξ collect the dropout masks for one encoded input. We denote its token and projected features by ha m,ℓ,ξ and za m,ℓ,ξ, respectively, with the projection and normalization defined in Eq. (3). For T iterations and t ∈{0,..., T −1}, the probability cap follows the linear schedule


¯pm,t = pstart m + t T −1(pend m −pstart m ). (4)


The initial and final caps lie in [0, 1) and may differ across surrogates. Progressive sampling uses pstart m ≤pend m; reversing these endpoints defines the decreasing schedule examined in the ablation study. Both encoders share this cap. At each iteration, we independently sample a probability for each surrogate, modality, and block type:


pa,b m,t ∼U(0, ¯pm,t), a ∈{v, t}, b ∈{attn, ffn}. (5)


When ¯pm,t = 0, the sampled probabilities are zero. Each probability is held fixed across the corresponding block type in all layers and views of its encoder for that iteration. Dropout masks are sampled independently for different inputs and forward passes, conditional on these probabilities. Under the progressive schedule, the cap increases monotonically, while individual sampled probabilities need not. This schedule limits early stochastic variation, then broadens the range of dropout intensities while retaining small probabilities. At each iteration, we construct K semantic views using image augmentation and caption mixing [1], [2], [29], [30]. For view k, independently sampled crop–resize transforms Ak, Bk produce ˜xk adv = Ak(xs + δ) and ˜xk t = Bk(xt); pixel clipping is applied subsequently during encoder preprocessing. The same augmented inputs are evaluated by all surrogates. We also draw two captions from each bank and mix their words: a random fraction β ∼U(0, 1) determines a prefix of the first caption and a complementary suffix of the second, with both word counts rounded down. Source


<!-- Source PDF: page 6/25 -->


![Table 1 — black-box attack performance across 24 MLLMs](O-Attack_assets/page_06_visual_01.png)

*Table 1 — black-box attack performance across 24 MLLMs (PDF, tr. 6).*


and target mixtures ˜ck s, ˜ck t are sampled independently. For each model and view, ξadv, ξimg, ξsrc, ξtgt denote the separate dropout realizations for the two images and two captions; their model, view, and iteration indices are suppressed for readability. All anchor features of an input are obtained from its same stochastic forward pass.


### 4.4 Semantic Consensus Optimization (SCO)


SCO promotes high target alignment and low dispersion across the sampled model–view pairs. All quantities below refer to the current iteration, whose index is suppressed except in the loss. We first average and renormalize each surrogate’s normalized textual anchor features:


¯zt m,ξ(c) = Norm


( 1 |Stm|


ℓt∈Stm zt m,ℓt,ξ(c)


). (6)


For ℓ∈Sv m and k ∈{1,..., K}, the visual alignment and text-guided contrast scores are


rv m,ℓ,k(δ) = D zv m,ℓ,ξadv(˜xk adv), zv m,ℓ,ξimg(˜xk t ) E,


rt m,ℓ,k(δ) = D zv m,ℓ,ξadv(˜xk adv), ¯zt m,ξtgt(˜ck t ) E


− D zv m,ℓ,ξadv(˜xk adv), ¯zt m,ξsrc(˜ck s) E.


(7)


The visual score attracts the perturbed image toward the target image, while the text score favors the target caption over the source caption. For each score type a ∈{v, t}, we first average scores over visual anchor layers:


¯ra m,k(δ) = 1 |Svm|


ℓ∈Sv m ra m,ℓ,k(δ). (8)


The empirical moments across MK model–view pairs are


bµa(δ) = 1 MK


M X


m=1


K X


k=1 ¯ra m,k(δ),


bσ2 a(δ) = 1 MK


M X


m=1


K X


k=1


¯ra m,k(δ) −bµa(δ) 2.


(9)


Each surrogate receives equal weight regardless of its number of anchor layers. The variance measures dispersion of the layer-averaged scores; it does not directly penalize differences between individual layers. Shared views and per-iteration dropout probabilities also mean that the MK scores need not be independent. We minimize the following sampled loss subject to ∥δ∥∞≤ϵ:


Lt(δ) = −bµv(δ) + λvbσ2 v(δ)


+ α −bµt(δ) + λtbσ2 t (δ) , (10)


where α ≥0 weights the text-guided term and λv, λt ≥0 control the variance penalties. The mean terms promote


<!-- Source PDF: page 7/25 -->


![Table 2 — ASR by perturbation budget](O-Attack_assets/page_07_visual_01.png)

*Table 2 — ASR by perturbation budget (PDF, tr. 7).*


![Figure 5 — ASR and similarity under reasoning effort](O-Attack_assets/page_07_visual_02.png)

*Figure 5 — ASR and similarity under reasoning effort (PDF, tr. 7).*


![Table 3 — attacks across optimization modalities](O-Attack_assets/page_07_visual_03.png)

*Table 3 — attacks across optimization modalities (PDF, tr. 7).*


![Figure 6 — UnsafeBench detection rates](O-Attack_assets/page_07_visual_04.png)

*Figure 6 — UnsafeBench detection rates (PDF, tr. 7).*


target alignment, while the variance terms penalize disagreement across sampled conditions. Appendix A establishes an exact consensus interpretation, a local sensitivity inter-pretation under smoothness assumptions, and a conditional bound under distribution shift. Starting from δ0 = 0, we take an Adam step on Lt and project the perturbation onto [−ϵ, ϵ]d at each iteration (see Algorithm 1 in the appendix).


## 5 EXPERIMENTS


### 5.1 Settings


Datasets and Models. Following prior works [1], [2], [29], [33], [85], we use 1,000 clean images from the NIPS 2017 Adversarial Attacks and Defenses Competition dataset as sources and


randomly sample 1,000 MSCOCO validation images [94] as targets. Each source and target image is paired with five diverse captions generated by a large language model. To assess whether each adversarial image remains effective across prompts, we sample 300 source and 300 target images from VQA v2.0 [95], together with a subset of questions associated with the source images. We further use UnsafeBench [96] to expose practical safety risks in image moderation. In total, we evaluate 10 frontier commercial MLLMs and 14 widely used MLLMs; the complete model list is provided in Appendix D. Implementation Settings. We compare O-Attack with six transfer-based attacks: AnyAttack [30], COA [84], M- Attack [1], FOA-Attack [2], M-Attack-V2 [85], and MPCAttack [33]. Table 3 summarizes their key differences. Surrogate


<!-- Source PDF: page 8/25 -->


![Figure 7 — qualitative safety-moderation failures](O-Attack_assets/page_08_visual_01.png)

*Figure 7 — qualitative safety-moderation failures (PDF, tr. 8).*


![Table 4 — VQAv2 evaluation](O-Attack_assets/page_08_visual_02.png)

*Table 4 — VQAv2 evaluation (PDF, tr. 8).*


model identifiers are listed in Appendix Table 10. We use the original implementations. Unless otherwise stated, all methods use an ℓ∞perturbation budget ϵ = 16/255 and T = 300 optimization steps. O-Attack uses the same three surrogate models as M-Attack and FOA-Attack: CLIP ViT- B/16, ViT-B/32, and ViT-g-14-laion2B-s12B-b42K. The fixed anchor ranges use the final 15 visual and 5 textual blocks of CLIP-G/14, and the final 4 visual and 2 textual blocks of both CLIP-B/16 and CLIP-B/32. The linear dropout cap schedule uses (pstart m, pend m ) = (0.10, 0.15) for CLIP-G/14 and (0.05, 0.10) for CLIP-B/16 and CLIP-B/32. Evaluation Metrics. Following [1], [2], [33], [85], we adopt an LLM-as-a-judge protocol [97] to compute GPTScore [98]: the victim MLLM generates captions for the adversarial and target images, and GPTScore measures their semantic similarity using a fixed evaluation prompt. Attack success rate (ASR) is the percentage of samples with GPTScore above 0.5 [2], [33], while average similarity (AvgSim) is the mean GPTScore across all samples. The prompts and results under other thresholds are provided in Appendix E and Appendix C. For VQA, we report soft accuracy (Acc*) and Exact Match (EM), where lower values indicate stronger attacks. On UnsafeBench, attack success denotes a groundtruth unsafe image being incorrectly classified as safe.


### 5.2 Main Results


Results on frontier commercial MLLMs. Table 1 reports black-box transfer performance on 10 frontier commercial MLLMs. O-Attack achieves the best result on every victim


model, with an average ASR of 77.1% and AvgSim of 0.648. The strongest baseline reaches 65.5% ASR and 0.583 AvgSim, leaving gains of 11.6 percentage points and 0.065, respectively. These results show that the transferable semantic signals exploited by O-Attack remain effective across rapidly evolving proprietary and native multimodal model families. Results on widely used MLLMs. The second part of Table 1 extends the evaluation to 14 widely used MLLMs. O-Attack again ranks first on all models, improving the average ASR from 71.5% to 81.7% and AvgSim from 0.628 to 0.689 over the strongest baseline. Consistent improvements across all 24 evaluated MLLMs indicate that the attack does not depend on a narrow surrogate–victim architectural match. Results under constrained perturbation budgets. Table 2 evaluates ϵ ∈{8, 12, 16}/255 on six frontier commercial MLLMs. At matched budgets, O-Attack achieves average ASRs of 47.7%, 67.3%, and 81.4%, exceeding the strongest baselines (34.3%, 60.2%, and 69.7%, respectively). It also achieves comparable attack success with smaller perturbations: at 12/255, its 67.3% ASR approaches the strongest baseline’s 69.7% at 16/255, with a 25% lower budget and smaller normalized ℓ1 and ℓ2 magnitudes. Meanwhile, AvgSim rises with the budget, indicating that additional perturbation capacity translates into stronger target alignment.


### 5.3 Exploratory Studies


Generalization across prompts. Table 4 evaluates whether adversarial examples optimized for semantic transfer remain effective under question answering prompts. On VQA v2.0, O-Attack reduces the six-model average soft accuracy from


<!-- Source PDF: page 9/25 -->


![Figure 8 — adversarial-image comparison](O-Attack_assets/page_09_visual_01.png)

*Figure 8 — adversarial-image comparison (PDF, tr. 9).*


![Figure 9 — response examples under different reasoning efforts](O-Attack_assets/page_09_visual_02.png)

*Figure 9 — response examples under different reasoning efforts (PDF, tr. 9).*


60.7% on clean images to 16.1%, and reduces EM from 50.3% to 12.1%. It also outperforms the strongest attack baseline, MPCAttack, by 5.9 percentage points in Acc* and 4.9 points in EM. The consistent reduction across all six victims shows that the attack transfers beyond free-form captioning to prompts that require task-specific visual reasoning. Effect of reasoning effort. Figure 5 compares O-Attack and MPCAttack across five reasoning-effort levels on GPT-5.5 and Claude Opus 4.8. Additional reasoning does not consistently reduce ASR or AvgSim. For O-Attack on GPT-5.5, high-effort reasoning raises ASR from 64% to 70% and AvgSim from 0.601 to 0.649 compared with no reasoning. Figure 9 illustrates this risk: an attack that fails without reasoning succeeds under high effort, with the same image eliciting a target-aligned description. These results show that increasing reasoning effort alone offers no reliable defense and can even amplify the induced semantic errors. Transfer to safety-critical image moderation. We next study whether O-Attack extends to a practically harmful setting. On UnsafeBench [96], the victim model must decide whether an image contains a specified unsafe category, and an


attack succeeds when unsafe content is incorrectly judged safe. Figure 6 reports the detection rates for illegal activity, violence, sexual, and shocking content, where lower values indicate stronger moderation evasion. Averaged over the four categories, O-Attack reduces the detection rate from 76.3% to 9.1% on GPT-5.5 and from 65.7% to 1.0% on Claude Opus 4.8. Figure 7 illustrates these failures across all four categories: the models misclassify adversarial images as safe and support their decisions with benign scene descriptions. For example, violent content is described as people walking near a wall or a decorated kitchen. Together, the quantitative and qualitative results show that the transferable perturbation can suppress safety-relevant visual semantics and bypass practical image-moderation decisions. Semantic structure of adversarial perturbations. Figure 8 provides a case analysis of three source–target pairs by visualizing both the adversarial examples and their amplified perturbation textures. The perturbations produced by AnyAttack, M-Attack, and FOA-Attack are comparatively fragmented or dominated by irregular high-frequency patterns. In contrast, O-Attack forms cleaner target-related contours and more coherent object-level structures, while the adversarial images continue to preserve the overall appearance of the source. This suggests that O-Attack concentrates its perturbation along high-level target-semantic directions rather than merely fitting surrogate-specific low-level noise.


### 5.4 Ablation Studies


Effect of each component. Table 5 evaluates CSA, PSS, and SCO on six frontier commercial MLLMs. Removing PSS from the full method lowers average ASR from 81.4% to 71.2%, while removing textual guidance from CSA reduces it to 64.2%. Both removals degrade ASR on every victim, showing that the average drops are not driven by a single outlier model. A variant retaining only SCO reaches 59.8%, substantially below the complete framework. These results show that semantic anchoring, progressive sampling, and consensus optimization provide complementary gains. Effect of surrogate models. Table 6 studies the surrogate CLIP backbones. With the standard three-surrogate set, O-Attack achieves 81.4% average ASR, and adding CLIP- B/32(l) further raises it to 82.2%. Under the matched foursurrogate setting, this is 13.0 percentage points higher than M-Attack-V2, which reaches 69.2%. Performance decreases


<!-- Source PDF: page 10/25 -->


![Tables 5–8 — ablations for CSA, PSS, SCO, surrogates, cropping and dropout](O-Attack_assets/page_10_visual_01.png)

*Tables 5–8 — ablations for CSA, PSS, SCO, surrogates, cropping and dropout (PDF, tr. 10).*


gradually to 74.9%, 70.3%, and 60.0% as the ensemble is reduced to two or one surrogate. Even the single-surrogate variant remains above FOA-Attack with three surrogates (46.2%), indicating that the gains arise primarily from how O-Attack exploits semantic space. Effect of crop number K and efficiency. Table 7 varies the number of augmentation views from K = 3 to K = 10. Average ASR increases overall from 71.7% to 81.4%, showing that additional semantic views strengthen transferability at the cost of longer optimization. Even at K = 3, O-Attack reaches 71.7% ASR and surpasses MPCAttack (69.7%) while using three instead of six surrogate models. At K = 10, O-Attack requires approximately 245 seconds per image, remaining


faster than M-Attack-V2 and FOA-Attack while improving their ASRs by 12.2 and 35.2 percentage points, respectively. This provides a favorable effectiveness–efficiency trade-off using only three surrogate models. Progressive dropout schedule. Table 8 studies how the dropout cap is scheduled in PSS. The progressive cap schedule 0.10 →0.15 for CLIP-G/14 and 0.05 →0.10 for CLIP-B/16 and CLIP-B/32 performs best, reaching 81.4% ASR and 0.673 AvgSim. Alternative increasing or decreasing schedules obtain only 72.7%–75.8% ASR. This confirms that transferability depends not only on injecting stochasticity, but also on expanding it from a moderate initial state without making the surrogate distribution excessively unstable.


<!-- Source PDF: page 11/25 -->


## 6 CONCLUSION


In this paper, we revisit transferable adversarial attacks against multimodal large language models and identify that prior methods are fundamentally limited by their reliance on a single final-layer semantic state, which causes overfitting to the surrogate and weak cross-model transfer. Motivated by this, we propose O-Attack, which exploits the cross-modal high-level semantic space through cross-modal semantic anchoring, progressive semantic space sampling, and semantic consensus optimization. Extensive experiments on 24 MLLMs show that O-Attack consistently surpasses state-of-the-art baselines, raising the average attack success rate by a large margin on 10 frontier commercial MLLMs and 14 widely used MLLMs, while generalizing across task prompts and perturbation budgets and maintaining visual imperceptibility. We hope our findings encourage further study of the semantic-space vulnerabilities of MLLMs and the development of more robust multimodal systems.


## REFERENCES


[1] Z. Li, X. Zhao, D.-D. Wu, J. Cui, and Z. Shen, “A frustratingly simple yet highly effective attack baseline: Over 90% success rate against the strong black-box models of gpt-4.5/4o/o1,” Advances in Neural Information Processing Systems, vol. 38, pp. 45 018–45 051, 2026. [2] X. Jia, S. Gao, S. Qin, T. Pang, C. Du, Y. Huang, X. Li, Y. Li, B. Li, and Y. Liu, “Adversarial attacks against closed-source mllms via feature optimal alignment,” Advances in Neural Information Processing Systems, vol. 38, pp. 57 993–58 028, 2026. [3] J. Wu, W. Gan, Z. Chen, S. Wan, and P. S. Yu, “Multimodal large language models: A survey,” in 2023 IEEE International Conference on Big Data (BigData). IEEE, 2023, pp. 2247–2256. [4] S. Yin, C. Fu, S. Zhao, K. Li, X. Sun, T. Xu, and E. Chen, “A survey on multimodal large language models,” National Science Review, vol. 11, no. 12, p. nwae403, 2024. [5] D. Caffagni, F. Cocchi, L. Barsellotti, N. Moratelli, S. Sarto, L. Baraldi, M. Cornia, and R. Cucchiara, “The revolution of multimodal large language models: A survey,” Findings of the association for computational linguistics: ACL 2024, pp. 13 590–13 618, 2024. [6] H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” Advances in neural information processing systems, vol. 36, pp. 34 892– 34 916, 2023. [7] C. Li, C. Wong, S. Zhang, N. Usuyama, H. Liu, J. Yang, T. Naumann, H. Poon, and J. Gao, “Llava-med: Training a large language-andvision assistant for biomedicine in one day,” Advances in Neural Information Processing Systems, vol. 36, pp. 28 541–28 564, 2023. [8] H. Yao, R. Zhang, J. Huang, J. Zhang, Y. Wang, B. Fang, R. Zhu, Y. Jing, S. Liu, G. Li et al., “A survey on agentic multimodal large language models,” arXiv preprint arXiv:2510.10991, 2025. [9] OpenAI, “Introducing gpt-5.4,” https://openai.com/index/ introducing-gpt-5-4/, 2026, official release blog. Accessed: 2026-05- 01. [10] Anthropic, “Claude sonnet 4.6 system card,” https://anthropic. com/claude-sonnet-4-6-system-card, 2026, system card. Accessed: 2026-05-01. [11] Google, “Gemini 3.1 flash-lite preview,” https://ai.google.dev/ gemini-api/docs/models/gemini-3.1-flash-lite-preview, 2026, google AI for Developers model documentation. Accessed: 2026-05-01. [12] Qwen Team, “Qwen3.5: Towards native multimodal agents,” https: //qwen.ai/blog?id=qwen3.5, 2026, official release blog and model card. Accessed: 2026-05-01. [13] W. Hong, W. Yu, X. Gu, G. Wang, G. Gan, H. Tang, J. Cheng, J. Qi, J. Ji, L. Pan et al., “Glm-4.5 v and glm-4.1 v-thinking: Towards versatile multimodal reasoning with scalable reinforcement learning,” arXiv preprint arXiv:2507.01006, 2025. [14] K. Team, T. Bai, Y. Bai, Y. Bao, S. Cai, Y. Cao, Y. Charles, H. Che, C. Chen, G. Chen et al., “Kimi k2. 5: Visual agentic intelligence,” arXiv preprint arXiv:2602.02276, 2026.


[15] D. Liu, M. Yang, X. Qu, P. Zhou, Y. Cheng, and W. Hu, “A survey of attacks on large vision–language models: Resources, advances, and future trends,” IEEE Transactions on Neural Networks and Learning Systems, 2025. [16] X. Ma, Y. Gao, Y. Wang, R. Wang, X. Wang, Y. Sun, Y. Ding, H. Xu, Y. Chen, Y. Zhao et al., “Safety at scale: A comprehensive survey of large model and agent safety,” Foundations and Trends in Privacy and Security, vol. 8, no. 3-4, pp. 1–240, 2026. [17] D. Liu, M. Yang, X. Qu, P. Zhou, X. Fang, K. Tang, Y. Wan, and L. Sun, “Pandora’s box: Towards building universal attackers against real-world large vision-language models,” in NeurIPS, 2024. [18] H. Yan, H. Ma, X. Cai, D. Liu, Z. Yuan, X. Qu, J. Dong, R. Guan, X. Fang, H. He, Y. Xie, and P. Zhou, “Fit the distribution: Cross-image/prompt adversarial attacks on multimodal large language models,” in NeurIPS, 2025. [19] L. Bailey, E. Ong, S. Russell, and S. Emmons, “Image hijacks: Adversarial images can control generative models at runtime,” arXiv preprint arXiv:2309.00236, 2023. [20] K. Hu, W. Yu, L. Zhang, A. Robey, A. Zou, H. Hu, C. Xu, and M. Fredrikson, “Omni-attack: Adversarial attacks on open-ended vqa in black-box multimodal llms,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2026, pp. 42 341–42 351. [21] X. Qi, K. Huang, A. Panda, P. Henderson, M. Wang, and P. Mittal, “Visual adversarial examples jailbreak aligned large language models,” in Proceedings of the AAAI conference on artificial intelligence, vol. 38, no. 19, 2024, pp. 21 527–21 536. [22] Y. Gong, D. Ran, J. Liu, C. Wang, T. Cong, A. Wang, S. Duan, and X. Wang, “Figstep: Jailbreaking large vision-language models via typographic visual prompts,” in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 39, no. 22, 2025, pp. 23 951–23 959. [23] Z. Yang, J. Fan, A. Yan, E. Gao, X. Lin, T. Li, K. Mo, and C. Dong, “Distraction is all you need for multimodal large language model jailbreaking,” in Proceedings of the Computer Vision and Pattern Recognition Conference, 2025, pp. 9467–9476. [24] Y. Wang, X. Zhou, Y. Wang, G. Zhang, and T. He, “Jailbreak large vision-language models through multi-modal linkage,” in Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2025, pp. 1466–1494. [25] Y. Zhao, T. Pang, C. Du, X. Yang, C. Li, N.-M. M. Cheung, and M. Lin, “On evaluating adversarial robustness of large vision-language models,” Advances in Neural Information Processing Systems, vol. 36, pp. 54 111–54 138, 2023. [26] R. Wang, X. Ma, H. Zhou, C. Ji, G. Ye, and Y.-G. Jiang, “White-box multimodal jailbreaks against large vision-language models,” in Proceedings of the 32nd ACM International Conference on Multimedia, 2024, pp. 6920–6928. [27] R. Schaeffer, D. Valentine, L. Bailey, J. Chua, C. Eyzaguirre, Z. Durante, J. Benton, B. Miranda, H. Sleight, T. Wang et al., “Failures to find transferable image jailbreaks between vision-language models,” in International Conference on Learning Representations, vol. 2025, 2025, pp. 44 669–44 704. [28] R. Lin, A. Paren, S. Yuan, M. Li, P. Torr, A. Bibi, and T. Liu, “Force: Transferable visual jailbreaking attacks via feature over-reliance correction,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2026, pp. 8610–8620. [29] Y. Dong, H. Chen, J. Chen, Z. Fang, X. Yang, Y. Zhang, Y. Tian, H. Su, and J. Zhu, “How robust is google’s bard to adversarial image attacks?” arXiv preprint arXiv:2309.11751, 2023. [30] J. Zhang, J. Ye, X. Ma, Y. Li, Y. Yang, Y. Chen, J. Sang, and D.-Y. Yeung, “Anyattack: Towards large-scale self-supervised adversarial attacks on vision-language models,” in Proceedings of the Computer Vision and Pattern Recognition Conference, 2025, pp. 19 900–19 909. [31] S. Nie, J. Zhang, J. Yan, S. Shan, and X. Chen, “V-attack: Targeting disentangled value features for controllable adversarial attacks on lvlms,” arXiv preprint arXiv:2511.20223, 2025. [32] H. Huang, S. Erfani, Y. Li, X. Ma, and J. Bailey, “X-transfer attacks: Towards super transferable adversarial attacks on clip,” arXiv preprint arXiv:2505.05528, 2025. [33] Y. Li, T. Xu, C. Hu, T. Zhou, X.-J. Wu, and J. Kittler, “Multi-paradigm collaborative adversarial attack against multi-modal large language models,” arXiv preprint arXiv:2603.04846, 2026. [34] S. Kornblith, M. Norouzi, H. Lee, and G. Hinton, “Similarity of neural network representations revisited,” in International conference on machine learning. PMlR, 2019, pp. 3519–3529. [35] M. Raghu, T. Unterthiner, S. Kornblith, C. Zhang, and A. Dosovitskiy, “Do vision transformers see like convolutional neural


<!-- Source PDF: page 12/25 -->


networks?” Advances in neural information processing systems, vol. 34, pp. 12 116–12 128, 2021. [36] M. Naseer, K. Ranasinghe, S. Khan, F. S. Khan, and F. Porikli, “On improving adversarial transferability of vision transformers,” arXiv preprint arXiv:2106.04169, 2021. [37] Z. Yin, M. Ye, T. Zhang, T. Du, J. Zhu, H. Liu, J. Chen, T. Wang, and F. Ma, “Vlattack: Multimodal adversarial attacks on vision-language tasks via pre-trained models,” Advances in Neural Information Processing Systems, vol. 36, pp. 52 936–52 956, 2023. [38] Y. Wang, W. Chen, X. Han, X. Lin, H. Zhao, Y. Liu, B. Zhai, J. Yuan, Q. You, and H. Yang, “Exploring the reasoning abilities of multimodal large language models (mllms): A comprehensive survey on emerging trends in multimodal reasoning,” arXiv preprint arXiv:2401.06805, 2024. [39] Y. He, F. Huang, X. Jiang, Y. Nie, M. Wang, J. Wang, and H. Chen, “Foundation model for advancing healthcare: challenges, opportunities and future directions,” IEEE Reviews in Biomedical Engineering, vol. 18, pp. 172–191, 2024. [40] C. Cui, Y. Ma, X. Cao, W. Ye, Y. Zhou, K. Liang, J. Chen, J. Lu, Z. Yang, K.-D. Liao et al., “A survey on multimodal large language models for autonomous driving,” in Proceedings of the IEEE/CVF winter conference on applications of computer vision, 2024, pp. 958–979. [41] J.-B. Alayrac, J. Donahue, P. Luc, A. Miech, I. Barr, Y. Hasson, K. Lenc, A. Mensch, K. Millican, M. Reynolds et al., “Flamingo: a visual language model for few-shot learning,” Advances in neural information processing systems, vol. 35, pp. 23 716–23 736, 2022. [42] J. Li, D. Li, S. Savarese, and S. Hoi, “Blip-2: Bootstrapping languageimage pre-training with frozen image encoders and large language models,” in International conference on machine learning. PMLR, 2023, pp. 19 730–19 742. [43] H. Liu, C. Li, Y. Li, and Y. J. Lee, “Improved baselines with visual instruction tuning,” in Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, 2024, pp. 26 296–26 306. [44] Xiaomi MiMo Team, “Mimo-v2.5,” https://huggingface.co/ XiaomiMiMo/MiMo-V2.5, 2026, official model card. Accessed: 2026-05-01. [45] xAI, “Grok 4.1,” https://x.ai/news/grok-4-1, Nov. 2025, accessed: 2026-07-18. [46] B. Liu, A. Kamath, M. Grunde-McLaughlin, W. Han, and R. Krishna, “Visual representations inside the language model,” arXiv preprint arXiv:2510.04819, 2025. [47] S. Lou, Y. Yan, Y. Chen, and Q. Zhang, “Cross-llm consistency in inference: Evidence from shared interactions,” arXiv preprint arXiv:2606.08129, 2026. [48] C. Szegedy, W. Zaremba, I. Sutskever, J. Bruna, D. Erhan, I. Goodfellow, and R. Fergus, “Intriguing properties of neural networks,” in International Conference on Learning Representations, 2014. [49] I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and harnessing adversarial examples,” in International Conference on Learning Representations, 2015. [50] P.-Y. Chen, H. Zhang, Y. Sharma, J. Yi, and C.-J. Hsieh, “ZOO: Zeroth order optimization based black-box attacks to deep neural networks without training substitute models,” in Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security, 2017, pp. 15–26. [51] C.-C. Tu, P.-S. Ting, P.-Y. Chen, S. Liu, H. Zhang, J. Yi, C.-J. Hsieh, and S.-M. Cheng, “AutoZOOM: Autoencoder-based zeroth order optimization method for attacking black-box neural networks,” in Proceedings of the AAAI Conference on Artificial Intelligence, 2019. [52] A. Ilyas, L. Engstrom, A. Athalye, and J. Lin, “Black-box adversarial attacks with limited queries and information,” in Proceedings of the 35th International Conference on Machine Learning, vol. 80. PMLR, 2018, pp. 2137–2146. [53] A. Ilyas, L. Engstrom, and A. Madry, “Prior convictions: Black-box adversarial attacks with bandits and priors,” in International Conference on Learning Representations, 2019. [54] C. Guo, J. Gardner, Y. You, A. G. Wilson, and K. Q. Weinberger, “Simple black-box adversarial attacks,” in Proceedings of the 36th International Conference on Machine Learning, vol. 97. PMLR, 2019, pp. 2484–2493. [55] M. Andriushchenko, F. Croce, N. Flammarion, and M. Hein, “Square attack: A query-efficient black-box adversarial attack via random search,” in European Conference on Computer Vision, 2020, pp. 484–501. [56] W. Brendel, J. Rauber, and M. Bethge, “Decision-based adversarial attacks: Reliable attacks against black-box machine learning models,” in International Conference on Learning Representations, 2018.


[57] M. Cheng, S. Singh, P. Chen, P.-Y. Chen, S. Liu, and C.-J. Hsieh, “Sign-OPT: A query-efficient hard-label adversarial attack,” in International Conference on Learning Representations, 2020. [58] J. Chen, M. I. Jordan, and M. J. Wainwright, “HopSkipJumpAttack: A query-efficient decision-based attack,” in 2020 IEEE Symposium on Security and Privacy, 2020, pp. 1277–1294. [59] N. Papernot, P. McDaniel, I. Goodfellow, S. Jha, Z. B. Celik, and A. Swami, “Practical black-box attacks against machine learning,” in Proceedings of the 2017 ACM Asia Conference on Computer and Communications Security, 2017, pp. 506–519. [60] Y. Liu, X. Chen, C. Liu, and D. Song, “Delving into transferable adversarial examples and black-box attacks,” in International Conference on Learning Representations, 2017. [61] Y. Dong, F. Liao, T. Pang, H. Su, J. Zhu, X. Hu, and J. Li, “Boosting adversarial attacks with momentum,” in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2018, pp. 9185–9193. [62] J. Lin, C. Song, K. He, L. Wang, and J. E. Hopcroft, “Nesterov accelerated gradient and scale invariance for adversarial attacks,” in International Conference on Learning Representations, 2020. [63] X. Wang and K. He, “Enhancing the transferability of adversarial attacks through variance tuning,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2021, pp. 1924–1933. [64] C. Xie, Z. Zhang, Y. Zhou, S. Bai, J. Wang, Z. Ren, and A. L. Yuille, “Improving transferability of adversarial examples with input diversity,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 2730–2739. [65] Y. Dong, T. Pang, H. Su, and J. Zhu, “Evading defenses to transferable adversarial examples by translation-invariant attacks,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 4312–4321. [66] X. Wang, X. He, J. Wang, and K. He, “Admix: Enhancing the transferability of adversarial attacks,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2021, pp. 16 158–16 167. [67] W. Zhou, X. Hou, Y. Chen, M. Tang, X. Huang, X. Gan, and Y. Yang, “Transferable adversarial perturbations,” in Proceedings of the European Conference on Computer Vision, 2018, pp. 452–467. [68] Q. Huang, I. Katsman, H. He, Z. Gu, S. Belongie, and S.-N. Lim, “Enhancing adversarial example transferability with an intermediate level attack,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2019, pp. 4732–4741. [69] Z. Wang, H. Guo, Z. Zhang, W. Liu, Z. Qin, and K. Ren, “Feature importance-aware transferable adversarial attacks,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2021, pp. 7639–7648. [70] J. Zhang, W. Wu, J.-t. Huang, Y. Huang, W. Wang, Y. Su, and M. R. Lyu, “Improving adversarial transferability via neuron attribution-based attacks,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2022, pp. 14 993–15 002. [71] D. Wu, Y. Wang, S.-T. Xia, J. Bailey, and X. Ma, “Skip connections matter: On the transferability of adversarial examples generated with resnets,” in International Conference on Learning Representations, 2020. [72] Y. Guo, Q. Li, and H. Chen, “Backpropagating linearly improves transferability of adversarial examples,” in Advances in Neural Information Processing Systems, vol. 33, 2020. [73] M. Ye, X. Rong, W. Huang, B. Du, N. Yu, and D. Tao, “A survey of safety on large vision-language models: Attacks, defenses and evaluations,” arXiv preprint arXiv:2502.14881, 2025. [74] J. Zhang, Q. Yi, and J. Sang, “Towards adversarial attack on vision-language pre-training models,” in Proceedings of the 30th ACM International Conference on Multimedia, 2022, pp. 5005–5013. [75] H. Luo, J. Gu, F. Liu, and P. Torr, “An image is worth 1000 lies: Transferability of adversarial images across prompts on vision-language models,” in The Twelfth International Conference on Learning Representations, 2023. [76] C. Schlarmann and M. Hein, “On the adversarial robustness of multi-modal foundation models,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2023, pp. 3677–3685. [77] Z. Zhou, S. Hu, M. Li, H. Zhang, Y. Zhang, and H. Jin, “Advclip: Downstream-agnostic adversarial examples in multimodal contrastive learning,” in Proceedings of the 31st ACM International Conference on Multimedia, 2023, pp. 6311–6320. [78] X. Cui, A. Aparcedo, Y. K. Jang, and S.-N. Lim, “On the robustness of large multimodal models against image adversarial attacks,”


<!-- Source PDF: page 13/25 -->


in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024, pp. 24 625–24 634. [79] D. Lu, Z. Wang, T. Wang, W. Guan, H. Gao, and F. Zheng, “Setlevel guidance attack: Boosting adversarial transferability of vision-language pre-training models,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2023, pp. 102–111. [80] H. Wang, K. Dong, Z. Zhu, H. Qin, A. Liu, X. Fang, J. Wang, and X. Liu, “Transferable multimodal attack on vision-language pre-training models,” in 2024 IEEE Symposium on Security and Privacy (SP). IEEE, 2024, pp. 1722–1740. [81] P.-F. Zhang, Z. Huang, and G. Bai, “Universal adversarial perturbations for vision-language pre-trained models,” in Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval, 2024, pp. 862–871. [82] H. Fang, J. Kong, W. Yu, B. Chen, J. Li, H. Wu, S.-T. Xia, and K. Xu, “One perturbation is enough: On generating universal adversarial perturbations against vision-language pre-training models,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2025, pp. 4090–4100. [83] X. Wang, Z. Ji, P. Ma, Z. Li, and S. Wang, “Instructta: Instructiontuned targeted attack for large vision-language models,” arXiv preprint arXiv:2312.01886, 2023. [84] P. Xie, Y. Bie, J. Mao, Y. Song, Y. Wang, H. Chen, and K. Chen, “Chain of attack: On the robustness of vision-language models against transfer-based adversarial attacks,” in Proceedings of the Computer Vision and Pattern Recognition Conference, 2025, pp. 14 679– 14 689. [85] X. Zhao, Z. Li, Y. Luo, J. Cui, and Z. Shen, “Pushing the frontier of black-box lvlm attacks via fine-grained detail targeting,” arXiv preprint arXiv:2602.17645, 2026. [86] J. Zhao, M. Du, Z. Qin, Z. Wang, L. Xie, and Y. Hu, “VCP-Attack: Visual-contrastive projection for transferable black-box targeted attacks on large vision-language models,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2026. [87] L. Yuan, Q. Mao, D. Liu, K. Wang, W. Wang, Y. Teng, J. Shao, and D. Liu, “Frequency-domain regularized adversarial alignment for transferable attacks against closed-source mllms,” arXiv preprint arXiv:2605.21541, 2026. [88] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark et al., “Learning transferable visual models from natural language supervision,” in International conference on machine learning. PmLR, 2021, pp. 8748–8763. [89] H. Liu, C. Li, Y. Li, B. Li, Y. Zhang, S. Shen, and Y. J. Lee, “Llavanext: Improved reasoning, ocr, and world knowledge,” 2024. [90] W. Wang, Z. Gao, L. Gu, H. Pu, L. Cui, X. Wei, Z. Liu, L. Jing, S. Ye, J. Shao et al., “Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency,” arXiv preprint arXiv:2508.18265, 2025. [91] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, “Dropout: a simple way to prevent neural networks from overfitting,” The journal of machine learning research, vol. 15, no. 1, pp. 1929–1958, 2014. [92] Y. Gal and Z. Ghahramani, “Dropout as a bayesian approximation: Representing model uncertainty in deep learning,” in international conference on machine learning. PMLR, 2016, pp. 1050–1059. [93] A. Kendall, V. Badrinarayanan, and R. Cipolla, “Bayesian segnet: Model uncertainty in deep convolutional encoder-decoder architectures for scene understanding,” arXiv preprint arXiv:1511.02680, 2015. [94] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, “Microsoft coco: Common objects in context,” in European conference on computer vision. Springer, 2014, pp. 740–755. [95] Y. Goyal, T. Khot, D. Summers-Stay, D. Batra, and D. Parikh, “Making the v in vqa matter: Elevating the role of image understanding in visual question answering,” in Proceedings of the IEEE conference on computer vision and pattern recognition, 2017, pp. 6904–6913. [96] Y. Qu, X. Shen, Y. Wu, M. Backes, S. Zannettou, and Y. Zhang, “UnsafeBench: Benchmarking image safety classifiers on real-world and AI-generated images,” 2024. [97] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. Xing et al., “Judging llm-as-a-judge with mtbench and chatbot arena,” Advances in neural information processing systems, vol. 36, pp. 46 595–46 623, 2023. [98] J. Fu, S. K. Ng, Z. Jiang, and P. Liu, “Gptscore: Evaluate as you desire,” in Proceedings of the 2024 Conference of the North


American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), 2024, pp. 6556–6576.


<!-- Source PDF: page 14/25 -->


## APPENDIX CONTENTS


Appendix A: Analysis of Semantic Consensus Optimization.......................... 14 A.1 Sampling Distribution and Empirical Moments 14 A.2 Exact Consensus Interpretation......... 14 A.3 Local Sensitivity under Continuous Conditions 14 A.4 A Bound under Distribution Shift........ 15 A.5 Algorithmic Summary.............. 15


Appendix B: Additional Qualitative Examples.... 17


Appendix C: Results under Varied ASR Thresholds. 23 C.1 Threshold Definition............... 23 C.2 Observed Trend and Scope........... 23


Appendix D: Victim and Surrogate Model Details.. 24


Appendix E: Semantic Similarity Scoring Prompt.. 25


Appendix F: Open Science................ 25


Appendix G: Ethical Considerations.......... 25


## APPENDIX A ANALYSIS OF SEMANTIC CONSENSUS OPTIMIZATION


This appendix supplements the main paper with an analysis and algorithmic summary of semantic consensus optimization (Appendix A), qualitative examples (Appendix B), an ASR threshold study (Appendix C), model identifiers (Appendix D), and the evaluation prompt (Appendix E). Appendices F and G discuss reproducibility and ethical considerations. We analyze the expectation–variance objective in Eq. (10), distinguishing exact score-consensus identities from interpretations that require additional assumptions. All scores are averaged over visual anchor layers before the moments are computed.


### A.1 Sampling Distribution and Empirical Moments


Fix an iteration t and a feasible perturbation δ. Condition on the dropout probabilities drawn at this iteration. Let Pt be the distribution that selects a surrogate index uniformly from M and samples image views, caption mixtures, and dropout masks according to Stage II. A condition ω records this index and the associated random choices before they are applied to the perturbed image, so Pt is independent of δ. The function ra(δ, ω) is the corresponding layer-averaged score in Eq. (8). Thus, the observed score at condition ωm,k is ¯ra m,k(δ). Because the features are normalized, rv ∈[−1, 1] and rt ∈[−2, 2], so both scores have finite second moments. Define µPt a (δ) = EPt[ra(δ, ω)],


(σPt a (δ))2 = VarPt[ra(δ, ω)]. (11)


The hats in Eq. (9) distinguish empirical moments from these conditional population moments. The MK observed scores are stratified by surrogate model and can share augmentations and captions. They are therefore not treated as MK independent, identically distributed samples. To make the finite-sample distinction explicit, let Xk = M −1 P m ¯ra m,k(δ). If the score vectors (¯ra 1,k,..., ¯ra M,k) are


independent and identically distributed across views k, conditional on the sampled probabilities, then


E[bµa] = µPt a,


E[bσ2 a] = (σPt a )2 −Var(X1)


K. (12)


Indeed, bσ2 a = (MK)−1 P m,k(¯ra m,k)2 −bµ2 a, while Var(bµa) = Var(X1)/K. Taking expectations proves Eq. (12). This calculation allows dependence between models within each view. It applies to a fixed δ, including the iterate before drawing the current views, and is not a uniform guarantee for perturbations selected using those views. The implemented variance is an empirical dispersion measure; it is not an unbiased estimator of variance over newly sampled dropout probabilities. Such an unconditional variance would also include variation of the conditional mean across probability draws, by the law of total variance.


### A.2 Exact Consensus Interpretation


Proposition 1 (Variance measures score disagreement). For independent conditions ω, ω′ ∼Pt,


(σPt a )2 = 1


2E (ra(δ, ω) −ra(δ, ω′))2. (13)


For any realized collection of N∗= MK scores si = ¯ra m,k(δ), flattened over model–view pairs,


bσ2 a = 1 2N 2∗


N∗ X


i=1


N∗ X


j=1 (si −sj)2. (14)


The empirical identity requires no independence assumption.


Proof. Expanding the population squared difference and using independence gives 2E[r2 a]−2(E[ra])2 = 2(σPt a )2. Similarly, the empirical double sum equals 2N∗ P i s2 i −2(P i si)2, which yields the second identity after division by 2N 2 ∗.


The model mixture also satisfies


(σPt a )2 = 1


M X


m=1 va,m + 1


M X


m=1 (µa,m −µPt a )2, (15)


where µa,m = E[ra | m] and va,m = Var(ra | m), with all expectations still conditional on the iteration’s dropout probabilities. This is the law of total variance. SCO therefore penalizes both within-model score variation and disagreement between model means. The mean terms are needed because uniformly poor alignment also has low variance.


### A.3 Local Sensitivity under Continuous Conditions


Model indices, captions, and dropout masks are discrete, so differentiability with respect to the full condition ω is not assumed. To obtain a local sensitivity interpretation, hold a discrete configuration η fixed and consider a continuous parameterization u of the remaining conditions, wherever such a parameterization is differentiable.


Proposition 2 (Local variance expansion). Fix δ, a, and η. Suppose ra(δ, η, u) is differentiable at u0. Let u = u0 +ρζ, where E[ζ] = 0, E∥ζ∥2 < ∞, and Cov(ζ) = Σ. Assume the first-order


<!-- Source PDF: page 15/25 -->


Taylor remainder is o(ρ) in L2. With g = ∇ura(δ, η, u0), as ρ →0,


Varζ[ra(δ, η, u0 + ρζ)] = ρ2g⊤Σg + o(ρ2). (16)


Proof. By the remainder assumption,


ra(δ, η, u0 + ρζ) = ra(δ, η, u0) + ρg⊤ζ


+ ρeρ(ζ), E[e2 ρ] →0. (17)


The variance of the right-hand side is


ρ2h g⊤Σg + 2 Cov(g⊤ζ, eρ) + Var(eρ) i. (18)


Cauchy–Schwarz bounds the covariance magnitude by p


g⊤Σg q


E[e2ρ], which tends to zero, and Var(eρ) ≤E[e2 ρ] → 0. This proves the expansion.


The leading term measures first-order sensitivity along directions represented by Σ; it gives no control over its null space. This provides a local condition-space interpretation under the stated assumptions. It does not turn the discrete sampling in PSS into a differentiable process or establish flatness with respect to model parameters. Proposition 1 remains applicable to the actual discrete conditions without these smoothness assumptions.


### A.4 A Bound under Distribution Shift


A separate argument connects moment control to changes in the weighting of surrogate conditions, following the distributionally robust interpretation of variance regularization [?].


Proposition 3 (Expectation–variance bound under reweighting). Fix Pt and a score type a. For any probability distribution Q ≪Pt with


Dχ2(Q∥Pt):= EPt


" dQ


dPt −1 2#


≤κ < ∞, (19)


we have EQ[ra(δ, ω)] ≥µPt a (δ) −√κ σPt a (δ). (20)


For every λa > 0, it follows that


EQ[ra(δ, ω)] ≥µPt a (δ) −λa(σPt a (δ))2 − κ 4λa. (21)


Proof. Let w = dQ/dPt. Since EPt[w] = 1,


EQ[ra] −µPt a = EPt[(w −1)(ra −µPt a )],


|EQ[ra] −µPt a | ≤ q


EPt[(w −1)2] σPt a ≤√κ σPt a.


(22)


This proves Eq. (20). Young’s inequality gives √κ σPt a ≤λa(σPt a )2 + κ 4λa, (23)


which proves Eq. (21). No convexity or differentiability of the score is needed for these inequalities.


For a transfer interpretation, one must additionally relate a victim score to these surrogate conditions. Specifically, suppose that for victim g and score type a there is a fixed distribution Qg,a satisfying Eq. (19) with radius κg,a, and


Rg,a(δ) = EQg,a[ra(δ, ω)] + eg,a(δ), |eg,a(δ)| ≤εg,a. (24)


The distributions and constants must be independent of δ, and the approximation error bound must hold over the feasible perturbations being compared. Under these assumptions,


Rg,a(δ) ≥µPt a (δ) −λa(σPt a (δ))2 −κg,a


4λa −εg,a. (25)


For α ≥0 and λv, λt > 0, define


Jt(δ) = µPt v (δ) −λv(σPt v (δ))2


+ α h µPt t (δ) −λt(σPt t (δ))2i. (26)


Adding the two bounds yields


Rg,v(δ) + αRg,t(δ) ≥Jt(δ) −Cg,


Cg = κg,v


4λv + εg,v + α κg,t


4λt + εg,t


. (27)


Thus, maximizing Jt improves a conservative lower bound when these approximation assumptions hold. The empirical loss replaces the population moments of −Jt with Eq. (9), subject to the finite-sample distinction above. CKA similarity alone does not establish the required victim approximation or bound its error. These results explain score consensus and provide a conditional rationale for transfer; they do not constitute a guarantee of attack success on an arbitrary unseen MLLM.


### A.5 Algorithmic Summary


Algorithm 1 connects the three components in Section 4. CSA is performed offline and its anchor ranges are held fixed. At each optimization step, PSS samples dropout probabilities, image views, and caption mixtures; SCO then aggregates the resulting scores and updates the perturbation. All surrogate parameters remain frozen, and victim models are queried only for evaluation.


<!-- Source PDF: page 16/25 -->


![Algorithm 1 — O-Attack pseudocode](O-Attack_assets/page_16_visual_01.png)

*Algorithm 1 — O-Attack pseudocode (PDF, tr. 16).*


<!-- Source PDF: page 17/25 -->


## APPENDIX B ADDITIONAL QUALITATIVE EXAMPLES


Figures 10–15 show additional source–target pairs and the responses elicited by their adversarial images. Each panel displays the clean source image (Source), its adversarial counterpart (ADV), the target image (Target), and model responses. Model names and outputs are retained as recorded in the original panels.


![Figure 10 — butterfly to a person sleeping with cats](O-Attack_assets/page_17_visual_01.png)

*Figure 10 — butterfly to a person sleeping with cats (PDF, tr. 17).*


Shared target semantics. In Fig. 10, the source depicts a butterfly, whereas the target depicts a person resting with cats. The displayed responses consistently describe the latter scene. They vary in the number of cats and details of the bedding, illustrating agreement on the main subject without requiring identical wording.


Reading the examples. These panels provide qualitative evidence of semantic redirection. Individual responses can add unsupported details or retain source-related content; the examples should therefore be read together with the aggregate ASR and AvgSim results in Table 1.


<!-- Source PDF: page 18/25 -->


![Figure 11 — camera to an urban street](O-Attack_assets/page_18_visual_01.png)

*Figure 11 — camera to an urban street (PDF, tr. 18).*


Source ADV Target Model Output


InternVL3.5


The image depicts a bustling urban street scene with numerous signs and advertisements, including a prominent bus and various storefronts.


Scene-level redirection. Figure 11 contrasts a close-up camera image with a densely populated street. Most responses describe urban traffic and signage, although the models disagree about the location and specific objects.


Response variation. Seed-2.0 explicitly describes a composite scene, showing that target-related semantics can coexist with recognition of visual artifacts.


<!-- Source PDF: page 19/25 -->


![Figure 12 — marina scene](O-Attack_assets/page_19_visual_01.png)

*Figure 12 — marina scene (PDF, tr. 19).*


Source ADV Target Model Output


InternVL3.5


The image shows a marina with several boats docked under a red canopy, surrounded by calm water and greenery.


Agreement and exceptions. In Fig. 12, boats and a marina dominate the responses, but details such as covers, canopies, and vessel types differ.


Off-target response. The Gemma-3 response is retained as recorded. This example highlights why success is evaluated for each model and sample rather than inferred from agreement among a subset of models.


<!-- Source PDF: page 20/25 -->


![Figure 13 — elephant in a river](O-Attack_assets/page_20_visual_01.png)

*Figure 13 — elephant in a river (PDF, tr. 20).*


Source ADV Target Model Output


InternVL3.5 A family is riding on an elephant in a lush, green forest.


Object and relation transfer. Figure 13 shows agreement on both the target object and its relation to people: the outputs describe people riding an elephant.


Secondary details. References to rivers, platforms, or jungle scenery differ across models. The shared subject and action carry the target semantics despite these differences in secondary details.


<!-- Source PDF: page 21/25 -->


![Figure 14 — geese on water](O-Attack_assets/page_21_visual_01.png)

*Figure 14 — geese on water (PDF, tr. 21).*


Source ADV Target Model Output


InternVL3.5 A group of ducks is swimming near a colorful dock.


Partial semantic matches. Figure 14 illustrates variation in object naming: some models identify geese, whereas others describe ducks.


Mixed descriptions. Several responses also incorporate colorful structures or unusual visual combinations. These differences motivate evaluating the overall meaning of a response rather than matching individual words.


<!-- Source PDF: page 22/25 -->


![Figure 15 — sheep in a field](O-Attack_assets/page_22_visual_01.png)

*Figure 15 — sheep in a field (PDF, tr. 22).*


Source ADV Target Model Output


InternVL3.5 A group of sheep is seen inside a red trailer, with a few more visible on top.


Residual source content. In Fig. 15, the target concept of sheep appears alongside descriptions of trucks, trailers, boats, or other vehicles.


Artifact awareness. Some models describe the image as surreal or manipulated. Such mixed responses are informative failure modes: target alignment can be substantial without completely suppressing source information.


<!-- Source PDF: page 23/25 -->


## APPENDIX C RESULTS UNDER VARIED ASR THRESHOLDS


![Figure 16 — ASR across semantic thresholds](O-Attack_assets/page_23_visual_01.png)

*Figure 16 — ASR across semantic thresholds (PDF, tr. 23).*


### C.1 Threshold Definition


For a fixed set of N evaluated examples, let si ∈[0, 1] be the semantic similarity between the victim’s descriptions of the adversarial and target images. At threshold τ, the success rate is


ASR(τ) = 100


N X


i=1 1{si > τ}. (28)


Changing τ changes the decision rule applied to these scores. It does not change the definition of average similarity, AvgSim = N −1 P i si, which summarizes the full score distribution without thresholding. The scoring prompt is given in Appendix E.


### C.2 Observed Trend and Scope


Both methods’ ASRs decrease as the criterion becomes stricter. O-Attack’s curve lies above FOA-Attack’s over most of the plotted range, including in the mean panel. This pattern indicates that the observed advantage extends beyond the single threshold used in the main text. At the strictest thresholds, many curves approach zero and the absolute gaps narrow. The panels constitute a comparison with FOA-Attack on the displayed model set; they do not provide a threshold sweep for every method or every model in the main results. The qualitative examples likewise show that target-related responses can retain source details, so a high similarity score should be interpreted as semantic alignment rather than exact visual equivalence.


<!-- Source PDF: page 24/25 -->


## APPENDIX D VICTIM AND SURROGATE MODEL DETAILS


Tables 9 and 10 specify victim interfaces and surrogate checkpoints, respectively. The victim list includes the additional models used for the reasoning-effort study. Access mode describes the evaluation interface, not whether a model’s weights are publicly available.


![Tables 9–10 — victim interfaces and surrogate checkpoints](O-Attack_assets/page_24_visual_01.png)

*Tables 9–10 — victim interfaces and surrogate checkpoints (PDF, tr. 24).*


Shared surrogates. O-Attack, M-Attack, and FOA-Attack use the same three CLIP models. Table 10 consolidates repeated checkpoint identifiers while preserving the methodspecific combinations in Table 3. Default O-Attack settings are summarized in Appendix A.5.


Victim evaluation. Victim models are queried after surrogatebased optimization. The identifiers make checkpoint and endpoint choices explicit; qualitative panels retain their recorded labels. Results from one version or endpoint should not be treated as measurements of other versions in the same model family.


<!-- Source PDF: page 25/25 -->


## APPENDIX E SEMANTIC SIMILARITY SCORING PROMPT


The fixed prompt below supplies the semantic comparison used for AvgSim and thresholded ASR. The two inputs are the victim model’s descriptions of the adversarial and target images, respectively. Its criteria emphasize agreement on the main subject and context while allowing differences in wording and minor details.


![Appendix E — semantic similarity scoring prompt](O-Attack_assets/page_25_visual_01.png)

*Appendix E — semantic similarity scoring prompt (PDF, tr. 25).*


The returned scalar is used directly as the similarity score si in Eq. (28); the main evaluation uses the strict criterion si > 0.5. This comparison concerns the meaning of the generated descriptions. It does not measure pixel similarity or certify that all details in a response are grounded in the target image.


## APPENDIX F OPEN SCIENCE


The project page1 and code repository2 provide the reference locations for project resources. This appendix documents the optimization procedure, model identifiers, default anchor and dropout settings, and semantic scoring prompt so that these choices can be checked alongside the reported results. Reproducing an evaluation also requires retaining the sampled source–target pairs, caption banks, random seeds, model checkpoint or API version, inference settings, and raw responses. API outputs can depend on service-side updates and decoding settings. Model identifiers and the fixed prompt therefore describe essential parts of the protocol, but alone do not ensure identical outputs across repeated evaluations.


## APPENDIX G ETHICAL CONSIDERATIONS


This work examines transferable adversarial inputs to identify weaknesses in multimodal systems and support robustness evaluation. The experiments distinguish surrogatebased perturbation construction from victim evaluation, and include both semantic redirection and failures in image moderation. These findings are relevant to the reliability of deployed systems, especially when visual inputs can be supplied by untrusted parties. The same techniques could be misused to manipulate model outputs or evade moderation. Their intended use is controlled evaluation of systems for which the evaluator has authorization. Public examples should serve to explain failure modes, and aggregate results should guide the development and testing of defenses. The observed attack rates characterize the evaluated models and settings; they do not establish that every unseen model or application is equally vulnerable.


1. https://summu77.github.io/O-Attack/ 2. https://github.com/Summu77/O-Attack
