# Contribution Title

**First Author1** [0000−1111−2222−3333], **Second Author2,3** [1111−2222−3333−4444], and **Third Author3** [2222−−3333−4444−5555]

1. Princeton University, Princeton NJ 08544, USA  
2. Springer Heidelberg, Europaplatz 3, 69115 Heidelberg, Germany; lncs@springer.com; http://www.springer.com/gp/computer-science/lncs  
3. ABC Institute, Ruprecht-Karls-University Heidelberg, Heidelberg, Germany  

Contact: {abc,lncs}@uni-heidelberg.de

> **Conversion note:** This Markdown file follows the 13-page PDF. Page headers, page numbers, and line-break artifacts from the PDF layout have been removed. Equations have been typeset in LaTeX and tables have been converted to Markdown tables. Placeholder text and incomplete citations present in the source PDF (for example, `Contribution Title`, author placeholders, and `[?,?]`) are retained rather than guessed or completed.

## Abstract

Exemplar-free class-incremental learning (EFCIL) requires preserving knowledge of previously learned classes without retaining historical images. Gaussian-based approaches address this challenge by maintaining class means and covariances, but these statistics become outdated as the feature representation evolves across tasks. Accurately adapting them remains challenging because current-task observations may provide limited coverage of old-class regions, leaving feature transformations insufficiently constrained. To address this issue, we propose an identity-regularized transport framework that combines real current-task observations with prototype-directed adversarial inputs to estimate representation changes between successive models. Specifically, we estimate two global linear transport mappings through identity-centered ridge regression, favoring conservative updates in weakly observed directions. The resulting mappings enable moment-specific Gaussian adaptation: class means are transported through the backbone space and the current projector, while covariances are updated directly in the projected space using an analytical transformation without Gaussian resampling. Extensive experiments on CIFAR-100, TinyImageNet, ImageNet-100, and CUB-200 demonstrate state-of-the-art performance across four standard EFCIL benchmarks.

**Keywords:** Continual Learning · Exemplar-Free Class-Incremental Learning · Gaussian Statistical Adaptation

# 1. Introduction

Continual learning (CL) aims to enable models to acquire new knowledge sequentially without forgetting previously learned information [1, 2]. In exemplar-free class-incremental learning (EFCIL), this challenge becomes particularly difficult because historical training images are unavailable when learning new classes [3, 4]. A common strategy is to preserve past knowledge through class-level statistics, such as feature means and covariances, which enable prototype-based or Gaussian classification [5, 6]. However, as the feature extractor evolves across tasks, the representations of previously learned classes may change, making their stored statistics inconsistent with the current feature space [7, 8]. Accurately adapting these statistics is therefore essential for mitigating catastrophic forgetting.

Existing EFCIL approaches address representation drift through prototype compensation and feature alignment. Other approaches mitigate forgetting through frozen representations and feature translation [9], prototype augmentation [10], or feature consolidation [3]. SDC [7] estimates prototype shifts from current-task observations, while ADC [11] introduces prototype-directed adversarial inputs to improve drift estimation near historical class regions. LDC [12] further employs learnable transformations to compensate for representation changes. Beyond prototype adaptation, AdaGauss [6] models classes as Gaussian distributions and adapts both their means and covariances across tasks. DPCR [4] further explores dual-projection shift estimation and classifier reconstruction using stored class statistics. More recent approaches, such as BiCyc [13] and GATF [14], incorporate alignment constraints into representation learning to improve feature consistency.

Despite these advances, accurately adapting historical Gaussian statistics remains challenging. First, current-task images provide paired observations of representation changes but may offer limited coverage of old-class regions [7, 11]. Consequently, transport mappings estimated from these observations can be poorly constrained in directions that are insufficiently represented. Second, class means and covariances capture different aspects of feature distributions, and their adaptation need not be performed in the same representation space. In particular, maintaining full backbone covariance matrices introduces substantial storage overhead, whereas sampling-based covariance adaptation incurs additional computation and sampling variability [6]. These limitations motivate a well-regularized transport mechanism that effectively updates both Gaussian moments without accessing historical images.

To address these challenges, we propose an identity-regularized transport framework for Gaussian statistical adaptation in EFCIL. After training the current representation, we select current-task images close to historical class prototypes and perturb them toward the corresponding old-class regions. The accepted adversarial inputs are combined with real current-task images to construct paired observations between successive representations. Using these observations, we estimate two global linear transport mappings through identity-centered ridge regression, encouraging conservative transformations in weakly observed directions. The resulting mappings enable moment-specific adaptation: class means are transported through the backbone space and subsequently projected using the current affine projector, while covariances are propagated analytically in the projected space. This design avoids storing backbone covariance matrices and eliminates Gaussian resampling during statistical adaptation.

Extensive experiments on CIFAR-100, TinyImageNet, ImageNet-100, and CUB-200 demonstrate the effectiveness of our approach. Our method achieves state-of-the-art performance in terms of both final accuracy and average incremental accuracy across these benchmarks.

Our main contributions are summarized as follows:

- We propose a Gaussian statistical adaptation framework that combines real current-task observations and prototype-directed adversarial inputs to estimate global transport mappings between successive representations.
- We introduce an identity-regularized transport scheme that updates class means through the backbone space and current projector, while adapting projected covariances analytically without Gaussian resampling.
- Extensive experiments on four standard EFCIL benchmarks demonstrate state-of-the-art performance in both final accuracy and average incremental accuracy across different incremental learning settings.

# 2. Related Work

## Exemplar-free class-incremental learning

Exemplar-free class-incremental learning (EFCIL) aims to acquire new knowledge without retaining historical training images [2, 6]. Existing approaches preserve previous knowledge through different mechanisms. Regularization-based methods constrain model updates to mitigate forgetting. For instance, Learning without Forgetting [15] distills previous predictions using current-task data, while EWC [16] penalizes changes to parameters important for earlier tasks. Alternatively, analytic methods maintain knowledge through closed-form classifier updates. ACIL [17] recursively updates a ridge-regression classifier over fixed representations. DS-AL [18] extends analytic learning with a dual-stream architecture to compensate for the limited fitting capacity of linear mappings. Another line of research retains compact class-level statistics instead of historical images. Our work follows this direction while allowing the feature representation to evolve across incremental tasks.

## Prototype and Gaussian statistics

Class prototypes and Gaussian distributions provide compact representations of previously learned classes. PASS [10] employs prototype augmentation and self-supervised learning to preserve previously acquired knowledge without storing exemplars. FeTrIL [9] employs a fixed feature extractor and translates current-class features to generate pseudo-features for old-class classifier training. FeCAM [5] models class-distribution heterogeneity through class-specific covariances and Mahalanobis-based classification. While fixed representations maintain the compatibility of stored statistics, continuously updating the feature extractor can change both the locations and variations of historical class distributions. To address this issue, AdaGauss [6] adapts old-class means and covariances across tasks while regularizing representation learning against dimensional collapse. Specifically, it learns an adapter from paired features of current-task images and updates stored Gaussian statistics by transforming sampled pseudo-features and re-estimating their moments. EFC [3] employs an Empirical Feature Matrix to regularize feature drift along directions important to previous tasks while leveraging Gaussian prototypes. Its extension, EFC++ [?], further introduces post-training prototype re-balancing to mitigate misalignment between stored prototypes and evolving representations. These approaches highlight the importance of preserving class-distribution information and adapting its statistics as the representation evolves.

## Semantic drift estimation and transport

Representation drift compensation seeks to align historical class representations with the evolving feature space. Existing approaches differ in how they estimate feature changes and construct the observations used for compensation. SDC [7] estimates prototype displacements from feature changes observed on current-task samples, whereas LDC [12] learns a mapping between successive feature spaces to correct historical prototypes. Recent work has also examined representational shifts from a linear transformation perspective [8], providing further insight into representation changes during continual learning. To obtain observations closer to old-class regions, ADC [11] perturbs current-task images toward stored prototypes and uses their feature changes for drift estimation. Beyond prototype correction, DPCR [4] combines task-wise and category-wise projections to estimate semantic shifts and reconstructs the classifier through ridge regression using calibrated class statistics.

Recent approaches further integrate transport estimation with representation learning. BiCyc [13] jointly optimizes forward and backward mappings through bidirectional alignment and cycle consistency, allowing representation learning and transport to evolve together. GATF [14] introduces a Mahalanobis-aligned analytic prior and a learned residual transformation, incorporating geometric constraints into the representation learning process. These approaches emphasize the interaction between feature-space evolution and the estimation of transformations for preserving historical knowledge.

In contrast, we focus on the statistical adaptation stage while retaining the underlying representation-learning objective. We combine real current-task observations with prototype-directed adversarial inputs to estimate two identity-regularized linear transport mappings. Unlike approaches that re-estimate Gaussian moments from transported samples [6, 14], our method updates class means through the backbone space and current projector, while propagating projected covariances analytically without resampling. This design enables separate adaptation of class locations and variations without storing backbone covariance matrices.

# 3. Preliminaries

## 3.1. Problem Definition

In exemplar-free class-incremental learning (EFCIL), a model learns sequentially from a series of labeled datasets

\[
\{\mathcal D_t\}_{t=1}^{T},\qquad
\mathcal D_t=\{(x_i,y_i)\}_{i=1}^{n_t},
\]

where \(\mathcal D_t\) denotes the training data at task \(t\) [?,?]. Each task introduces a disjoint class set \(\mathcal C_t\), such that

\[
\mathcal C_i\cap\mathcal C_j=\varnothing\quad\text{for }i\ne j.
\]

During task \(t\), only \(\mathcal D_t\) is accessible, while historical images cannot be stored or revisited. The learner may retain model parameters and compact class-level statistics from previous tasks [?,?]. After learning task \(t\), the model must recognize all seen classes

\[
\mathcal C_{\leq t}=\bigcup_{j=1}^{t}\mathcal C_j
\]

without task identity at inference.

## 3.2. Gaussian-Based Exemplar-Free Class-Incremental Learning

Without access to historical images, past knowledge can be preserved through compact class-level statistics. Gaussian-based approaches represent each class using its feature mean and covariance [5, ?,?]. Let \(z^t:\mathcal X\to\mathbb R^{1\times S}\) denote the projected feature extractor after task \(t\), where \(S\) is the feature dimension and feature vectors are represented as rows.

For a class \(c\) introduced at task \(t\), let

\[
\mathcal X_c=\{x:(x,c)\in\mathcal D_t\}
\]

denote its training images. The corresponding class statistics are computed as

\[
\mu_c^t=\frac{1}{|\mathcal X_c|}\sum_{x\in\mathcal X_c}z^t(x),
\tag{1}
\]

\[
\Sigma_c^t=\operatorname{Cov}_{x\in\mathcal X_c}[z^t(x)].
\]

Here, \(\mu_c^t\in\mathbb R^{1\times S}\) describes the class location, while \(\Sigma_c^t\in\mathbb R^{S\times S}\) captures within-class variation. Together, they parameterize the Gaussian approximation \(\mathcal N(\mu_c^t,\Sigma_c^t)\).

**Representation drift.** When the feature extractor evolves from \(z^{t-1}\) to \(z^t\), the feature distributions of previously learned classes may change in both location and shape [?,?,?]. Consequently, their stored means and covariances become outdated with respect to the current representation. Since historical images are unavailable, these statistics cannot be directly recomputed. Their adaptation therefore requires estimating representation changes from the information available at the current task [?,?].

## 3.3. Prior Statistical Adaptation Paradigm

A representative approach to Gaussian-based EFCIL separates representation learning from the subsequent adaptation of historical class statistics [?,?]. This process consists of two stages.

**Stage I: Representation learning.** At task \(t\), the previous feature extractor \(z^{t-1}\) is frozen, while the current extractor \(z^t\) is trained on \(\mathcal D_t\). To acquire new knowledge while preserving previous representations, training combines classification and knowledge distillation [?,?]. Following AdaGauss [?], an additional anti-collapse regularizer is employed to maintain feature diversity. The training objective is

\[
\mathcal L_{\mathrm{rep}}^t=
\mathcal L_{\mathrm{CE}}^t+
\lambda_{\mathrm{KD}}\mathcal L_{\mathrm{KD}}^t+
\mathcal L_{\mathrm{AC}}^t.
\tag{2}
\]

Here, \(\mathcal L_{\mathrm{CE}}^t\) learns the new classes, \(\mathcal L_{\mathrm{KD}}^t\) aligns the current representation with the previous model through a learnable distiller, and \(\mathcal L_{\mathrm{AC}}^t\) discourages dimensional collapse. The coefficient \(\lambda_{\mathrm{KD}}\) balances the distillation term. Knowledge distillation is omitted for the initial task.

**Stage II: Statistical adaptation.** After representation learning, both \(z^{t-1}\) and \(z^t\) are fixed. An adaptation mapping \(A^t:\mathbb R^{1\times S}\to\mathbb R^{1\times S}\) can be estimated from paired features of current-task images by minimizing the alignment objective [?,?]:

\[
\mathcal L_{\mathrm{align}}^t(A^t)=
\mathbb E_{x\sim\mathcal D_t}
\left[\left\|A^t(z^{t-1}(x))-z^t(x)\right\|_2^2\right].
\tag{3}
\]

The estimated mapping approximates the transformation between successive feature spaces. In Gaussian adaptation, such as AdaGauss [?], the adapter is also regularized against dimensional collapse. Historical class statistics are then updated by sampling pseudo-features from stored Gaussian distributions, transforming them through the adapter, and re-estimating their means and covariances.

The two-stage formulation separates the learning of new representations from the adaptation of historical statistics. In this work, we retain the representation-learning objective in Stage I and focus on Stage II, investigating how the observations used for transport estimation, the regularization of the estimated mappings, and the propagation of Gaussian moments can be jointly considered.

# 4. Method

## 4.1. Overview and Motivation

Our framework aims to adapt historical Gaussian class statistics to the evolving representation without revisiting old-class images. Current-task images provide paired observations of feature changes between successive models, but these observations may offer limited coverage of old-class regions. To address this limitation, we supplement real current-task images with adversarial inputs directed toward historical class prototypes [?]. The combined observations are used to estimate two global linear transport mappings, regularized toward the identity to discourage unsupported transformations in weakly observed directions.

We distinguish between backbone and projected feature representations:

\[
h_t(x)\in\mathbb R^{1\times d},
\]

\[
z_t(x)=h_t(x)P_t^\top+b_t\in\mathbb R^{1\times S},
\tag{4}
\]

where \(h_t\) denotes the backbone feature extractor, and \(P_t\in\mathbb R^{S\times d}\) and \(b_t\in\mathbb R^{1\times S}\) define the affine projector. For each class \(c\), we retain its backbone mean \(m_c\), projected mean \(\mu_c\), and projected covariance \(\Sigma_c\).

Following the representation-learning objective described in Section 3 [?], we compute the initial class statistics from the first-task data. At each subsequent task, the representation is updated using the same objective, after which both the previous and current models are frozen. For each old class, we select current-task images close to its stored prototype under the previous model and perturb them toward that prototype. The accepted adversarial inputs are combined with real current-task images to construct paired features in both the backbone and projected spaces. These pairs are then used to estimate two identity-regularized transport mappings.

The two mappings are employed for different moment updates. Historical class means are transported in the backbone space and subsequently passed through the current projector to obtain updated projected prototypes. In contrast, stored covariances are transported directly in the projected space through a closed-form linear transformation. This design avoids storing backbone covariance matrices and eliminates Gaussian resampling during covariance adaptation. Finally, the adapted old-class statistics are combined with those computed from new classes for inference and retained for subsequent tasks.

## 4.2. Candidate Selection

To construct prototype-directed adversarial inputs, we first select current-task images whose features are close to historical class prototypes [?]. Since images of previously learned classes are unavailable, the candidates are drawn from \(\mathcal D_t\). Selecting nearby images reduces the initial feature discrepancy to the target prototype, providing suitable starting points for subsequent adversarial optimization.

For each old class \(c\in\mathcal C_{\leq t-1}\), we measure the Euclidean distance between the projected feature of each current-task image and the stored class mean under the frozen previous model:

\[
d_i=\left\|z^{t-1}(x_i)-\mu_c^{t-1}\right\|_2,
\quad i=1,\ldots,n_t.
\tag{5}
\]

where \(\mu_c^{t-1}\) denotes the projected mean of class \(c\) retained from the previous task.

We then select the \(r\) images with the smallest distances for each old class:

\[
I_c=\operatorname{argsort}_{i=1,\ldots,n_t}(d_i)[1:r].
\tag{6}
\]

where \(r\leq n_t\) is the number of candidates per class. Each selected image \(x_i\), \(i\in I_c\), is associated with the target old class \(c\) and serves as an initialization for the adversarial generation described below.

## 4.3. Adversarial Sample Generation

Given the selected candidates, we generate adversarial inputs whose representations approach the corresponding old-class prototypes. Following the prototype-directed perturbation strategy [?], we optimize each selected image under the frozen previous feature extractor to reduce its distance to the target prototype.

For each selected image \(x_i\), \(i\in I_c\), and its target old class \(c\), we define the prototype-matching objective as

\[
\mathcal L_{\mathrm{adv}}(x,c)=
\left\|z^{t-1}(x)-\mu_c^{t-1}\right\|_2^2.
\tag{7}
\]

Starting from \(x^{(0)}=x_i\), we iteratively update the input using normalized gradient descent:

\[
x^{(k+1)}=x^{(k)}-
\eta\frac{\nabla_x\mathcal L_{\mathrm{adv}}(x^{(k)},c)}
{\left\|\nabla_x\mathcal L_{\mathrm{adv}}(x^{(k)},c)\right\|_2}.
\tag{8}
\]

where \(k=0,\ldots,K-1\), \(\eta\) denotes the step size, and \(K\) is the number of optimization steps. Only the input is updated, while the parameters of \(z^{t-1}\) remain fixed.

To filter inputs that do not reach the target class region, we employ the previous nearest-class-mean classifier. An adversarial input \(x^{(K)}\) is accepted only if

\[
\operatorname*{arg\,min}_{j\in\mathcal C_{\leq t-1}}
\left\|z^{t-1}(x^{(K)})-\mu_j^{t-1}\right\|_2^2=c.
\tag{9}
\]

The accepted inputs from all old classes form \(\mathcal A_t\). Together with real current-task images, they provide paired observations under the previous and current models for estimating both transport mappings.

## 4.4. Identity-Regularized Transport Estimation

The real current-task images and accepted adversarial inputs provide paired observations of representation changes between successive models. However, these observations may not sufficiently constrain the transformation across all feature directions. Fitting their correspondences alone can therefore yield poorly determined transformations outside the observed feature span. To address this issue, we regularize the transport mappings toward the identity, favoring conservative updates when the available observations provide limited evidence for change.

Let

\[
\mathcal U_t=\{u_i\}_{i=1}^{N}
\]

denote the collection of real current-task images and accepted adversarial inputs in \(\mathcal A_t\). We extract their paired representations under the frozen previous and current models and arrange them as

\[
H^-=[h^{t-1}(u_i)]_{i=1}^{N},\qquad
H^+=[h^t(u_i)]_{i=1}^{N},
\]

\[
Z^-=[z^{t-1}(u_i)]_{i=1}^{N},\qquad
Z^+=[z^t(u_i)]_{i=1}^{N}.
\tag{10}
\]

Here, \(H^-,H^+\in\mathbb R^{N\times d}\) and \(Z^-,Z^+\in\mathbb R^{N\times S}\) represent the paired features in the backbone and projected spaces, respectively. Both pairs are constructed from the same real and adversarial inputs.

For either feature pair \((X^-,X^+)\), with \(X^-,X^+\in\mathbb R^{N\times q}\) and \(q\in\{d,S\}\), we estimate a global linear transport mapping by solving

\[
\Phi=\operatorname*{arg\,min}_{W\in\mathbb R^{q\times q}}
\left\{\left\|X^-W-X^+\right\|_F^2+
\lambda\left\|W-I_q\right\|_F^2\right\}.
\tag{11}
\]

where \(\lambda>0\) controls the regularization strength and \(I_q\) denotes the \(q\)-dimensional identity matrix. The first term estimates representation changes from observed feature correspondences, while the second penalizes deviations from the identity transformation.

The objective admits a unique closed-form solution:

\[
\Phi=\left((X^-)^\top X^-+\lambda I_q\right)^{-1}
\left((X^-)^\top X^++\lambda I_q\right).
\tag{12}
\]

Unlike conventional zero-centered ridge regularization, the identity-centered penalty favors preserving the previous representation unless the observed correspondences support its modification. Increasing \(\lambda\) further constrains the estimated mapping toward the identity.

Applying this formulation to \((H^-,H^+)\) yields the backbone transport map \(\Phi_h\in\mathbb R^{d\times d}\), while \((Z^-,Z^+)\) yields the projected-space map \(\Phi_z\in\mathbb R^{S\times S}\). The regularization coefficients \(\lambda_h\) and \(\lambda_z\) are selected independently using held-out real current-task feature pairs. For each candidate coefficient, the corresponding map is fitted on a training subset of real pairs and evaluated on the held-out subset. After selecting the coefficients, both mappings are re-estimated using all real and accepted adversarial observations. The resulting maps are used for mean and covariance adaptation, respectively.

## 4.5. Mean and Covariance Transport

Given the estimated mappings \(\Phi_h\) and \(\Phi_z\), we adapt historical Gaussian statistics without accessing old-class images. Class means are transported through the backbone space, while covariances are updated directly in the projected space, avoiding the storage of backbone covariance matrices.

**Mean transport.** For each old class \(c\in\mathcal C_{\leq t-1}\), we update its backbone mean using \(\Phi_h\) and apply the current affine projector to obtain the projected prototype:

\[
m_c^t=m_c^{t-1}\Phi_h,
\]

\[
\mu_c^t=m_c^tP_t^\top+b_t.
\tag{13}
\]

The updated backbone mean \(m_c^t\) is retained for subsequent task transitions.

**Covariance transport.** The stored projected covariance is updated using \(\Phi_z\). Under the row-vector convention, the covariance transformation is

\[
\Sigma_c^t=\Phi_z^\top\Sigma_c^{t-1}\Phi_z.
\tag{14}
\]

This transformation preserves positive semidefiniteness and updates covariances analytically, avoiding Gaussian resampling and Monte Carlo estimation [?].

For each new class \(c\in\mathcal C_t\), \(m_c^t\) and \(\mu_c^t\) are computed as empirical means of \(h_t(x)\) and \(z_t(x)\), respectively, while \(\Sigma_c^t\) is the empirical projected covariance.

**Inference and memory.** We employ a covariance-aware Mahalanobis classifier inspired by FeCAM [5]. For each class, the projected covariance is regularized as

\[
\widetilde{\Sigma}_c^t=\Sigma_c^t+\gamma\bar v_c^t I_S,
\qquad
\bar v_c^t=\frac{1}{S}\operatorname{tr}(\Sigma_c^t),
\tag{15}
\]

where \(\gamma>0\) controls the shrinkage strength. We then normalize the marginal variances:

\[
D_c^t=\operatorname{diag}\left(\operatorname{diag}(\widetilde{\Sigma}_c^t)\right),
\]

\[
R_c^t=(D_c^t)^{-1/2}\widetilde{\Sigma}_c^t(D_c^t)^{-1/2}.
\tag{16}
\]

For a test image \(x\), let

\[
\widehat z_t(x)=\frac{z_t(x)}{\|z_t(x)\|_2},
\qquad
\widehat\mu_c^t=\frac{\mu_c^t}{\|\mu_c^t\|_2}.
\]

Prediction is performed over all seen classes:

\[
\delta_c(x)=\widehat z_t(x)-\widehat\mu_c^t,
\]

\[
\widehat y(x)=\operatorname*{arg\,min}_{c\in\mathcal C_{\leq t}}
\delta_c(x)(R_c^t)^{-1}\delta_c(x)^\top.
\tag{17}
\]

After task \(t\), we retain \((m_c^t,\mu_c^t,\Sigma_c^t)\) for all seen classes, together with the current model. Covariance regularization is applied only at inference, while the original statistics are preserved for future adaptation. No historical images or generated adversarial inputs are stored. The class-statistic memory requires

\[
\mathcal O\left(|\mathcal C_{\leq t}|(d+S+S^2)\right).
\tag{18}
\]

# 5. Experiments

## 5.1. Experimental Setup

**Datasets and protocols.** We evaluate our method on four EFCIL benchmarks: CIFAR-100, TinyImageNet, ImageNet-100, and CUB-200. Following standard protocols, CIFAR-100, TinyImageNet, and ImageNet-100 are trained from scratch, while CUB-200 uses a pretrained backbone. We consider \(T\in\{10,20\}\) class-disjoint tasks and report average incremental accuracy (\(A_{\mathrm{inc}}\)) and final accuracy (\(A_{\mathrm{last}}\)).

**Baselines.** We compare against regularization-based methods (EWC, LwF), prototype-based approaches (SDC, PASS, FeTrIL, FeCAM), and recent EFCIL methods (EFC, ADC, LDC, AdaGauss, DPCR). AdaGauss [?] serves as our primary baseline for evaluating statistical adaptation.

### Table 1. Average incremental accuracy and final accuracy on CIFAR-100 and TinyImageNet

Average incremental accuracy \(A_{\mathrm{inc}}\) and final accuracy \(A_{\mathrm{last}}\) (%) on CIFAR-100 and TinyImageNet in the cold-start setting. Results are mean ± standard deviation. Best results are bold in the source PDF.

| Method | CIFAR-100 T=10 A_last | CIFAR-100 T=10 A_inc | CIFAR-100 T=20 A_last | CIFAR-100 T=20 A_inc | TinyImageNet T=10 A_last | TinyImageNet T=10 A_inc | TinyImageNet T=20 A_last | TinyImageNet T=20 A_inc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EWC | 30.9±1.9 | 50.4±1.7 | 17.0±1.6 | 34.2±2.1 | 18.5±1.8 | 34.3±2.3 | 11.3±1.9 | 26.8±2.5 |
| LwF (ECCV 2016) | 31.9±1.1 | 51.8±1.5 | 17.6±1.2 | 39.2±1.7 | 27.1±1.5 | 39.6±2.0 | 15.2±1.6 | 31.5±2.1 |
| SDC (CVPR 2020) | 40.6±0.9 | 56.2±1.3 | 32.3±1.0 | 46.6±1.4 | 29.5±1.1 | 43.8±1.5 | 26.3±1.2 | 40.6±1.7 |
| PASS (CVPR 2021) | 30.8±1.2 | 48.3±1.1 | 17.6±0.8 | 31.1±1.3 | 24.5±0.6 | 39.5±1.0 | 18.5±1.4 | 30.4±1.9 |
| FeTrIL (WACV 2023) | 34.9±0.5 | 51.2±1.1 | 23.3±1.4 | 37.9±1.2 | 31.0±0.9 | 45.3±1.8 | 25.9±1.2 | 39.9±1.2 |
| FeCAM (NeurIPS 2023) | 32.4±0.5 | 48.7±0.9 | 21.1±1.0 | 34.5±1.3 | 30.9±0.9 | 44.9±1.4 | 24.9±0.8 | 37.9±1.4 |
| EFC (ICLR 2024) | 43.5±0.8 | 58.1±1.2 | 32.4±0.9 | 47.0±1.3 | 34.5±1.1 | 47.9±1.5 | 28.4±1.2 | 42.1±1.6 |
| ADC (CVPR 2024) | 46.5±1.2 | 61.4±1.6 | 35.1±1.4 | 51.7±1.8 | 32.3±1.5 | 43.0±1.9 | 18.1±1.6 | 36.0±2.1 |
| LDC (ECCV 2024) | 45.4±1.6 | 59.5±1.9 | 35.5±1.9 | 51.9±2.3 | 34.2±1.1 | 46.8±1.6 | 24.9±2.2 | 38.2±2.7 |
| AdaGauss (NeurIPS 2024) | 46.8±1.2 | 60.9±1.0 | 37.9±1.0 | 54.4±0.8 | 32.9±0.9 | 45.8±1.3 | 27.5±1.2 | 39.5±1.1 |
| DPCR (ICML 2025) | 50.2±0.7 | 62.8±1.1 | 39.8±1.2 | 54.8±0.9 | 34.3±1.8 | 46.9±0.9 | 25.6±0.7 | 39.3±0.6 |
| BiCyc (ICLR 2026) | 50.6±0.9 | 63.2±1.3 | 41.5±1.1 | 56.5±1.3 | 35.4±0.8 | 49.1±1.4 | 30.2±1.1 | 44.2±1.3 |
| GATF (ECCV 2026) | 52.5±0.5 | 64.3±0.3 | 44.3±0.5 | 57.2±0.4 | 37.6±0.3 | 51.6±0.7 | 30.9±0.5 | 45.3±1.4 |
| Ours | 54.6±0.3 | 67.4±0.2 | 45.4±0.7 | 60.1±0.5 | 38.5±0.3 | 51.6±0.9 | 34.0±0.6 | 46.6±1.2 |
| Ours + AdvAttack | 55.2±0.3 | 67.6±0.3 | 46.6±0.3 | 60.6±0.5 | 39.1±0.3 | 52.0±0.9 | 34.2±0.6 | 46.8±1.1 |

*Notes from the source:* `*` Mean only, as reported by GATF. `†` AdaGauss re-run under the authors' protocol (same distillation weight, 5 seeds). Ours: mean ± standard deviation over 5 seeds.

## 5.2. Implementation Details

**Representation learning.** Our implementation builds upon AdaGauss [?], retaining its representation-learning objective while replacing the statistical adaptation stage. We employ a ResNet-18 backbone with 512-dimensional features projected into a 64-dimensional space. Training follows the AdaGauss protocol, with a pretrained backbone used for CUB-200.

**Statistical adaptation.** For each old class, we select \(r\) current-task images and generate adversarial inputs using \(K\) normalized gradient steps with step size \(\eta\). Real and accepted adversarial observations are combined to estimate the backbone and projected transport mappings \(\Phi_h\) and \(\Phi_z\). Their regularization coefficients \(\lambda_h\) and \(\lambda_z\) are selected independently using held-out current-task feature pairs. Class means and covariances are updated analytically as described in Section 4.5.

**Inference.** We use the covariance-aware Mahalanobis classifier with covariance shrinkage and correlation normalization, following Section 4.5.

### Table 2. Transport space of class means and covariances

Transport space of the class means \(\mu_c\) (rows) and covariances \(\Sigma_c\) (columns). The source table reports paired values in each cell; the meaning/order of the two values is not explained in the visible caption.

| Mean transport space \(\mu_c\) | Covariance transport space \(\Sigma_c=S\) | Covariance transport space \(\Sigma_c=512\) |
|---|---:|---:|
| 512 | 55.24 / 59.16† | **55.39 / 59.40** |
| S | 54.19 / 55.29 | 54.29 / 55.79 |

### Table 1 (continued). Results on ImageNet-100 and CUB-200

The PDF presents this as the continuation of the benchmark results table, with ImageNet-100 and CUB-200 columns.

| Method | ImageNet-100 T=10 A_last | ImageNet-100 T=10 A_inc | ImageNet-100 T=20 A_last | ImageNet-100 T=20 A_inc | CUB-200 T=10 A_last | CUB-200 T=10 A_inc | CUB-200 T=20 A_last | CUB-200 T=20 A_inc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EWC | 25.1±2.8 | 40.6±3.3 | 13.7±2.1 | 29.2±2.5 | 15.8±0.7 | 32.6±0.5 | 12.3±0.8 | 27.2±0.6 |
| LwF (ECCV 2016) | 33.4±2.2 | 51.5±1.6 | 18.6±1.6 | 41.3±1.9 | 30.4±1.1 | 46.1±1.0 | 19.4±1.6 | 34.7±1.8 |
| SDC (CVPR 2020) | 35.4±1.9 | 50.1±1.6 | 19.4±1.0 | 36.5±1.4 | 50.3±1.3 | 60.5±1.2 | 27.9±1.4 | 40.1±1.6 |
| PASS (CVPR 2021) | 26.4±1.3 | 45.7±0.2 | 14.4±1.2 | 31.7±0.4 | 27.0±0.9 | 42.3±0.9 | 18.1±1.2 | 36.9±1.1 |
| FeTrIL (WACV 2023) | 36.2±1.2 | 52.6±0.6 | 26.6±1.5 | 42.4±2.1 | 36.9±0.7 | 48.2±0.6 | 34.6±1.0 | 45.3±0.9 |
| FeCAM (NeurIPS 2023) | 38.7±1.0 | 54.8±0.5 | 29.0±1.3 | 44.6±2.0 | 40.2±0.8 | 54.9±1.0 | 36.2±1.1 | 48.9±1.3 |
| EFC (ICLR 2024) | 50.9±1.1 | 61.3±1.2 | 38.6±1.2 | 50.5±1.5 | 51.0±0.6 | 63.3±0.7 | 46.1±1.0 | 59.3±1.3 |
| ADC (CVPR 2024) | 38.3±1.2 | 55.5±1.5 | 25.1±1.3 | 43.4±1.7 | 49.5±0.9 | 58.8±1.1 | 35.4±1.4 | 48.3±1.4 |
| LDC (ECCV 2024) | 51.4‡±1.2‡ | 69.4‡±0.6‡ | 28.5±1.7 | 46.5±2.7 | 47.5±0.7 | 55.7±1.3 | 27.2±1.1 | 39.8±2.1 |
| AdaGauss (NeurIPS 2024) | 51.1±1.2 | 65.0±1.4 | 42.6±1.6 | 57.4±1.9 | 52.9±0.8 | 63.4±1.3 | 45.0±1.3 | 57.0±1.0 |
| DPCR (ICML 2025) | 49.9±0.8 | 64.8±1.1 | 37.3±1.6 | 54.7±0.7 | – | – | – | – |
| BiCyc (ICLR 2026) | 52.7±0.9 | 66.8±1.4 | 43.8±1.4 | 58.2±1.8 | 53.7±0.7 | 64.0±0.8 | 43.7±1.4 | 55.9±1.2 |
| GATF (ECCV 2026) | 53.2 | 67.4 | 44.7 | 59.1 | 53.7±0.6 | 63.5±0.4 | 46.2±0.8 | 57.7±0.8 |
| Ours | 54.1±0.4 | 67.6±0.2 | 45.9±0.5 | 60.3±0.5 | 58.9±0.6 | 68.5±1.2 | 51.3±0.8 | 61.9±1.0 |
| Ours + AdvAttack | 54.7±0.3 | 67.9±0.3 | 46.7±0.3 | 60.8±0.5 | 59.2±0.8 | 68.6±1.3 | 52.8±0.7 | 62.4±1.1 |

*Source-table note:* `‡` markers are reproduced as shown. The PDF does not provide an explanation for these markers in the visible footnote.

### Table 3. Impact of ADC hyperparameters on CIFAR-100 (T=10)

Mean over 5 seeds. Without ADC: \(A_{\mathrm{inc}}=67.37\), \(A_{\mathrm{last}}=54.64\). The source states that its selected setting is in bold, but the text extraction does not reliably preserve the bold formatting for all cells.

**(a) Impact of iterations**

| Iterations | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| \(A_{\mathrm{inc}}\) | 67.55 | 67.67 | 67.67 | 67.68 | 67.71 |
| \(A_{\mathrm{last}}\) | 55.19 | 55.31 | 55.40 | 55.35 | 55.37 |

**(b) Impact of \(\alpha\)**

| \(\alpha\) | 8 | 16 | 25 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| \(A_{\mathrm{inc}}\) | 67.67 | 67.63 | 67.62 | 67.62 | 67.57 |
| \(A_{\mathrm{last}}\) | 55.40 | 55.24 | 55.24 | 55.19 | 55.07 |

**(c) Impact of the number of samples**

| Samples | 25 | 50 | 100 | 200 | 300 | 500 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| \(A_{\mathrm{inc}}\) | – | – | – | – | – | – | – |
| \(A_{\mathrm{last}}\) | – | – | – | – | – | – | – |

# References

1. M. De Lange, R. Aljundi, M. Masana, S. Parisot, X. Jia, A. Leonardis, G. Slabaugh, and T. Tuytelaars, “A continual learning survey: Defying forgetting in classification tasks,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 44, no. 7, pp. 3366–3385, 2021.
2. M. Masana, X. Liu, B. Twardowski, M. Menta, A. D. Bagdanov, and J. Van De Weijer, “Class-incremental learning: survey and performance evaluation on image classification,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 45, no. 5, pp. 5513–5533, 2022.
3. S. Magistri, T. Trinci, J. van de Weijer, A. Bagdanov et al., “Elastic feature consolidation for cold start exemplar-free incremental learning,” in *International Conference on Learning Representations*, vol. 2024, 2024, pp. 31 909–31 931.
4. R. He, D. Fang, Y. Xu, Y. Cui, M. Li, C. Chen, Z. Zeng, and H. Zhuang, “Semantic shift estimation via dual-projection and classifier reconstruction for exemplar-free class-incremental learning,” *arXiv preprint arXiv:2503.05423*, 2025.
5. D. Goswami, Y. Liu, B. Twardowski, and J. Van De Weijer, “FeCAM: Exploiting the heterogeneity of class distributions in exemplar-free continual learning,” *Advances in Neural Information Processing Systems*, vol. 36, pp. 6582–6595, 2023.
6. G. Rypeść, S. Cygert, T. Trzciński, and B. Twardowski, “Task-recency bias strikes back: Adapting covariances in exemplar-free class incremental learning,” *Advances in Neural Information Processing Systems*, vol. 37, pp. 63 268–63 289, 2024.
7. L. Yu, B. Twardowski, X. Liu, L. Herranz, K. Wang, Y. Cheng, S. Jui, and J. van de Weijer, “Semantic drift compensation for class-incremental learning,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2020, pp. 6982–6991.
8. J. Kim, Y. Kim, and J.-y. Sohn, “Measuring representational shifts in continual learning: A linear transformation perspective,” *arXiv preprint arXiv:2505.20970*, 2025.
9. G. Petit, A. Popescu, H. Schindler, D. Picard, and B. Delezoide, “FeTrIL: Feature translation for exemplar-free class-incremental learning,” in *2023 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*. IEEE, 2023, pp. 3900–3909.
10. F. Zhu, X.-Y. Zhang, C. Wang, F. Yin, and C.-L. Liu, “Prototype augmentation and self-supervision for incremental learning,” in *2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2021, pp. 5867–5876.
11. D. Goswami, A. Soutif-Cormerais, Y. Liu, S. Kamath, B. Twardowski, J. van de Weijer et al., “Resurrecting old classes with new data for exemplar-free continual learning,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2024, pp. 28 525–28 534.
12. A. Gomez-Villa, D. Goswami, K. Wang, A. D. Bagdanov, B. Twardowski, and J. van de Weijer, “Exemplar-free continual representation learning via learnable drift compensation,” in *European Conference on Computer Vision*. Springer, 2024, pp. 473–490.
13. H. Xu and B. Krawczyk, “Two-way is better than one: Bidirectional alignment with cycle consistency for exemplar-free class-incremental learning,” *arXiv preprint arXiv:2606.05675*, 2026.
14. H. Xu and B. Krawczyk, “Geometry-anchored transport framework for exemplar-free class-incremental learning,” in *European Conference on Computer Vision*. Springer, 2026, pp. 299–316.
15. Z. Li and D. Hoiem, “Learning without forgetting,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 40, no. 12, pp. 2935–2947, 2017.
16. J. Kirkpatrick, R. Pascanu, N. Rabinowitz, J. Veness, G. Desjardins, A. A. Rusu, K. Milan, J. Quan, T. Ramalho, A. Grabska-Barwinska et al., “Overcoming catastrophic forgetting in neural networks,” *Proceedings of the National Academy of Sciences*, vol. 114, no. 13, pp. 3521–3526, 2017.
17. H. Zhuang, Z. Weng, H. Wei, R. Xie, K.-A. Toh, and Z. Lin, “ACIL: Analytic class-incremental learning with absolute memorization and privacy protection,” *Advances in Neural Information Processing Systems*, vol. 35, pp. 11 602–11 614, 2022.
18. H. Zhuang, R. He, K. Tong, Z. Zeng, C. Chen, and Z. Lin, “DS-AL: A dual-stream analytic learning for exemplar-free class-incremental learning,” in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 38, no. 15, 2024, pp. 17 237–17 244.

---

**End of converted PDF content.**
