######################## plot TSNE #######################
# 断点打在 o = self.to_out(c)

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ============================================================
# 1. 提取特征
# ============================================================

q_feat = (q[0, 0].detach().float() / self.scale).cpu()
v_feat = v[0, 0].detach().float().cpu()
c_feat = c[0].detach().float().cpu()

# q_feat: [17, 1280]
# v_feat: [21682, 1280]
# c_feat: [17, 1280]

n_q = q_feat.shape[0]
n_v = v_feat.shape[0]
n_c = c_feat.shape[0]

assert n_q == n_c

# ============================================================
# 2. 为每个 Value 分配对应的 Query 标签
# ============================================================

# attn: [1, 1, 17, 21682]
# labels: [21682]

labels = attn[0, 0].detach().float().argmax(dim=0).cpu().numpy()

assert len(labels) == n_v

# ============================================================
# 3. 联合 PCA 降维
# ============================================================

features = torch.cat(
    [q_feat, v_feat, c_feat], dim=0
).numpy()

# features: [21716, 1280]

# pca = PCA(
#     n_components=50,
#     random_state=42
# )

# features_pca = pca.fit_transform(features)

pca = PCA(n_components=50, random_state=42)

v_pca = pca.fit_transform(v_feat.numpy())
q_pca = pca.transform(q_feat.numpy())
c_pca = pca.transform(c_feat.numpy())

features_pca = np.concatenate(
    [q_pca, v_pca, c_pca], axis=0
)

# features_pca: [21716, 50]

print(
    f"PCA explained variance ratio: "
    f"{pca.explained_variance_ratio_.sum():.4f}"
)

# ============================================================
# 4. 联合 t-SNE 降维
# ============================================================

embedding = TSNE(
    n_components=2,
    perplexity=30,
    metric="cosine",
    init="pca",
    learning_rate="auto",
    random_state=42,
    verbose=1
).fit_transform(features_pca)

# embedding: [21716, 2]

q_2d = embedding[:n_q]
v_2d = embedding[n_q:n_q + n_v]
c_2d = embedding[n_q + n_v:]

# q_2d: [17, 2]
# v_2d: [21682, 2]
# c_2d: [17, 2]

# ============================================================
# 5. 为每个 Query 分配高区分度颜色
# ============================================================

palette = np.array(plt.get_cmap("tab20").colors)

# 优先使用不同色系，再使用相同色系的浅色
color_order = [
    0, 2, 4, 6, 8,
    10, 12, 14, 16, 18,
    1, 3, 5, 7, 9,
    11, 13, 15, 17, 19
]

colors = palette[color_order[:n_q]]

# ============================================================
# 6. 绘制散点图
# ============================================================

plt.figure(figsize=(12, 12))

# Values V：小散点，颜色由最大注意力对应的 Query 决定
plt.scatter(
    *v_2d.T,
    c=colors[labels],
    s=5,
    alpha=0.35,
    label="Values V",
    zorder=1
)

# Queries Q：三角形
plt.scatter(
    *q_2d.T,
    c=colors,
    s=100,
    marker="^",
    edgecolors="black",
    linewidths=0.8,
    label="Queries Q",
    zorder=3
)

# Outputs C：星形
plt.scatter(
    *c_2d.T,
    c=colors,
    s=200,
    marker="*",
    edgecolors="black",
    linewidths=0.8,
    label="Outputs C",
    zorder=4
)

plt.xlim(-100, 100)
plt.ylim(-100, 100)

plt.xticks(np.arange(-100, 101, 20))
plt.yticks(np.arange(-100, 101, 20))

plt.gca().set_aspect("equal", adjustable="box")

plt.legend()
plt.tight_layout()
plt.savefig("layer0_tsne.png", dpi=300)
plt.close()

######################## plot TSNE with fixed K #######################

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
from openTSNE import TSNE

# 提取特征
q0 = x[0].detach().float().cpu()
q1 = (q[0][0].detach().float() / self.scale).cpu()
k1 = k[0][0].detach().float().cpu()
# 为每个 Key 分配最大注意力权重对应的 Query
labels = attn[0][0].detach().float().argmax(dim=0).cpu().numpy()
# # 仅对 k1 进行 t-SNE，建立固定参考空间
cache_path = "k1_tsne.pkl"
if os.path.exists(cache_path):
    with open(cache_path, "rb") as f:
        embedding = pickle.load(f)
else:
    embedding = TSNE(
        n_components=2,
        perplexity=30,
        metric="cosine",
        random_state=42,
        verbose=True
    ).fit(k1.numpy())
    with open(cache_path, "wb") as f:
        pickle.dump(embedding, f)
# 将 q0 和 q1 映射到固定的参考空间
z_q = embedding.transform(torch.cat([q0, q1], dim=0).numpy())
# 保持原来的数据排列顺序
z = np.concatenate([z_q, np.asarray(embedding)], axis=0)
# 为每个 Query 分配不同颜色
n = len(q1)
colors = np.random.default_rng(42).uniform(0, 1, (n, 3))
# 绘图
plt.figure(figsize=(12, 12))
plt.scatter(*z[2*n:].T, c=colors[labels], s=5, alpha=0.35,label='Keys')
plt.scatter(*z[:n].T, c=colors, s=80, marker='^',edgecolors='black', linewidths=0.5,label='Original Queries')
plt.scatter(*z[n:2*n].T, c=colors, s=80, marker='o',edgecolors='black', linewidths=0.5,label='Projected Queries')
plt.xlim(-100, 100)
plt.ylim(-100, 100)
plt.xticks(np.arange(-100, 101, 20))
plt.yticks(np.arange(-100, 101, 20))
plt.gca().set_aspect('equal', adjustable='box')
plt.legend()
plt.tight_layout()
plt.savefig('layer8_qk_tsne.png', dpi=300)
plt.close()

######################### plot query similarity ########################

import torch.nn.functional as F
import matplotlib.pyplot as plt

q0 = F.normalize(x[0].detach().float().cpu(), dim=-1)
q1 = F.normalize(q[0].detach().float().cpu(), dim=-1)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

idx = (q0 @ q0.T).mean(dim=1).argsort(descending=True)

for a, feat, title in zip(ax, [q0, q1], ['q', 'wq']):
    sim = feat @ feat.T
    sim = sim[idx][:, idx]

    im = a.imshow(sim, cmap='RdBu_r', vmin=-1, vmax=1)
    a.set_title(title)
    fig.colorbar(im, ax=a)

plt.tight_layout()
plt.savefig('layer7_wq_similarity.png', dpi=300)
plt.close()

######################### plot attention similarity ########################

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# attn shape: (1, 1, 513, 12760)
A = attn[0][0].detach().float().cpu()

# 1. 原始 Attention Cosine Similarity
q0 = F.normalize(A, dim=-1)
sim0 = q0 @ q0.T

# 2. Centered Attention Cosine Similarity
q1 = A - A.mean(dim=-1, keepdim=True)
q1 = F.normalize(q1, dim=-1)
sim1 = q1 @ q1.T

# 完全均匀的 Attention 无法计算 Pearson 相关系数
valid = (A - A.mean(dim=-1, keepdim=True)).norm(dim=-1) > 1e-12
sim1[~(valid[:, None] & valid[None, :])] = float('nan')

# 3. 计算平均相似度（排除对角线）
mask = ~torch.eye(len(A), dtype=torch.bool)

mean0 = sim0[mask].mean().item()
mean1 = sim1[mask].nanmean().item()

print(f"Attention Cosine Similarity: {mean0:.6f}")
print(f"Centered Attention Similarity: {mean1:.6f}")

# 4. 根据原始 Attention 相似度排序
idx = sim0.mean(dim=1).argsort(descending=True)

# 5. 绘图
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

for axi, sim, title, vmin, mean in zip(
    ax,
    [sim0, sim1],
    ['Attention Cosine Similarity', 'Centered Attention Similarity'],
    [0, -1],
    [mean0, mean1]
):
    sim = sim[idx][:, idx]

    im = axi.imshow(sim, cmap='RdBu_r', vmin=vmin, vmax=1)

    axi.set_title(f'{title}\nMean: {mean:.4f}')
    axi.set_xlabel('Query Index (Sorted)')
    axi.set_ylabel('Query Index (Sorted)')

    fig.colorbar(im, ax=axi)

plt.tight_layout()
plt.savefig('layer0_att_similarity.png', dpi=300)
plt.close()

######################### plot cross attention similarity by epoch ########################

import numpy as np
import matplotlib.pyplot as plt

wq = [.0014055559877,.9883413314819,.9985645413399,.9994714856148,.9997269511223,.9998334050179,.9998878240585,.9999192357063]
sa = np.array([
[.0261119324714,.1351031661034,.5185974240303,.8477745652199,.9381931424141,.9681825041771],
[.9824112057686,.9880258440971,.9913771748543,.9935936927795,.9949954748154,.9959881305695],
[.9968284368515,.9973337054253,.9977320432663,.9980620145798,.9983133673668,.9985201358795],
[.9987204074860,.9988555908203,.9989718198776,.9990757703781,.9991608262062,.9992352128029],
[.9993116259575,.9993658661842,.9994146227837,.9994601011276,.9994986057281,.9995332360268],
[.9995701313019,.9995972514153,.9996221065521,.9996459484100,.9996663928032,.9996854066849],
[.9997060298920,.9997213482857,.9997358918190,.9997497797012,.9997620582581,.9997735619545],
[.9997861981392,.9997958540916,.9998048543930,.9998136758804,.9998216629028,.9998291730881]])
cross = np.r_[3.234896939829923e-05,sa[:-1,-1]]
fig, ax = plt.subplots(figsize=(12,6))
x = np.arange(8)*7+1
for i in range(8):
    if i%2==0: ax.axvspan(i*7,(i+1)*7,color='#eef0f2',zorder=0)
    ax.text(i*7+3.5,1.075,f'S{i}',ha='center',va='center',fontsize=12)
ys=np.column_stack([cross,sa]).ravel()
ax.plot(np.arange(1,57),ys,color='#e87a2b',lw=1.8,zorder=2)
ax.scatter([j for j in range(1,57) if (j-1)%7!=0],sa.ravel(),color='#e87a2b',s=19,label='Self-Attention (logged)',zorder=3)
ax.scatter(x,cross,color='#2b79b8',s=45,label='Cross-Attention input',zorder=4)
ax.plot(x,wq,'--D',color='#218e80',lw=1.6,ms=5,label=r'Cross-Attention $W_q$',zorder=3)
for i,(xx,yy) in enumerate(zip(x,wq)):
    ax.annotate(f'{yy:.4f}',(xx,yy),xytext=(0,9 if i<2 or i%2==0 else -17),textcoords='offset points',ha='center',color='#218e80',fontsize=9)
ax.scatter(56,sa[-1,-1],s=115,facecolors='none',edgecolors='#444444',linewidths=1.5,zorder=5)
ax.annotate(f'{sa[-1,-1]:.4f}',(56,sa[-1,-1]),xytext=(1,-28),textcoords='offset points',ha='right',color='#e87a2b',fontsize=13,fontweight='bold')
ax.set(xlim=(-.4,56.6),ylim=(-.015,1.045),xlabel='Block index',ylabel='Mean cosine similarity',xticks=np.arange(0,57,7),yticks=np.arange(0,1.01,.2))
ax.grid(axis='y',linestyle='--',alpha=.3)
ax.spines[['top','right']].set_visible(False)
handles,labels=ax.get_legend_handles_labels()
ax.legend([handles[i] for i in [1,0,2]],[labels[i] for i in [1,0,2]],loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
fig.tight_layout()
fig.savefig('/mnt/data/attention_similarity_v2.png',dpi=300,bbox_inches='tight')
fig.savefig('/mnt/data/attention_similarity_v2.svg',bbox_inches='tight')
fig.savefig('/mnt/data/attention_similarity_v2.pdf',bbox_inches='tight')
plt.show()
