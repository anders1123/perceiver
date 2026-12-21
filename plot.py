######################## plot TSNE #######################
# 断点打在 o = self.to_out(c)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, hsv_to_rgb
from openTSNE import TSNE

batch, head = 0, 0

# q、v 的形状为 [B, H, N, D]，a 的形状为 [B, Nq, H, D]
Q = (q[batch, head].detach().float() / self.scale).cpu().numpy()
V = v[batch, head].detach().float().cpu().numpy()
Z = a[batch, :, head, :].detach().float().cpu().numpy()
attention = attn[batch, head].detach()

assert Q.shape == Z.shape
assert Q.shape[1] == V.shape[1]
assert attention.shape == (len(Q), len(V))

# 每个 Value token 用注意力权重最大的 Query 的颜色
labels = attention.argmax(dim=0).cpu().numpy()


# 只用 V 建立二维嵌入
v_embedding = TSNE(
    n_components=2,
    perplexity=30,
    metric="cosine",
    initialization="random",  # 修改
    random_state=42,
    n_jobs=4,
    verbose=True,
).fit(V)  # 修改

# 把 Q 和 Z 映射到 V 的二维嵌入中
projected = np.asarray(
    v_embedding.transform(
        np.concatenate([Q, Z], axis=0),  # 修改
        perplexity=30,
    )
)
Q_2d, Z_2d = np.split(projected, [len(Q)])
V_2d = np.asarray(v_embedding)

# 用黄金比例步长分配色相，同一 Query 编号在两张图中使用相同颜色
query_indices = np.arange(len(Q))
hues = (query_indices * ((5 ** 0.5 - 1) / 2)) % 1
colors = hsv_to_rgb(np.column_stack((
    hues, np.full(len(Q), 0.85), np.full(len(Q), 0.85),
)))

fig, ax = plt.subplots(figsize=(12, 12))
ax.scatter(
    *V_2d.T, c=colors[labels], s=5, alpha=0.35, linewidths=0,
    label="Value Tokens V", zorder=1,
)
ax.scatter(
    *Z_2d.T, c=colors, s=120, marker="o", edgecolors="black",
    linewidths=0.8, label="Outputs Z", zorder=3,
)
ax.scatter(
    *Q_2d.T, c=colors, s=120, marker="^", edgecolors="black",
    linewidths=0.8, label="Queries Q", zorder=4,
)
# 坐标轴设置
ax.set_xlim(-100, 100)
ax.set_ylim(-100, 100)

ax.set_xticks(np.arange(-100, 101, 20))
ax.set_yticks(np.arange(-100, 101, 20))
ax.set_aspect("equal", adjustable="box")
ax.legend(loc="upper right", fontsize=12)
fig.tight_layout()
fig.savefig("layer0_qkv_tsne.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 超过 16 个 Query 时，按获得最大注意力权重的 Patch 数量选前 16 个
if len(query_indices) > 16:
    patch_counts = np.bincount(labels, minlength=len(Q))
    query_indices = np.argsort(-patch_counts, kind="stable")[:16]
attention_to_plot = attention[query_indices.tolist()].float().cpu().numpy()

# 复用总览图的坐标范围和刻度
xlim, ylim = ax.get_xlim(), ax.get_ylim()
xticks, yticks = ax.get_xticks(), ax.get_yticks()

ncols = min(4, len(query_indices))
nrows = (len(query_indices) + ncols - 1) // ncols
fig_attn, axes = plt.subplots(
    nrows, ncols,
    figsize=(4.5 * ncols, 4.5 * nrows),
    sharex=True,
    sharey=True,
    squeeze=False,
    constrained_layout=True,
)

for panel, i, weights in zip(axes.flat, query_indices, attention_to_plot):
    color = colors[i]

    # 当前 Query 的最小权重为白色，最大权重为该 Query 的颜色
    norm = Normalize(vmin=float(weights.min()), vmax=float(weights.max()))
    cmap = LinearSegmentedColormap.from_list(
        f"query_{i}", ["#ffffff", color]
    )

    # 先画低权重点，减少高权重点被遮挡
    order = np.argsort(weights)
    dots = panel.scatter(
        V_2d[order, 0], V_2d[order, 1],
        c=weights[order], cmap=cmap, norm=norm,
        s=3, linewidths=0, zorder=1,
    )

    panel.scatter(
        *Z_2d[i], color=color, marker="o", s=90,
        edgecolors="black", linewidths=0.8,
        label="Output Z", zorder=3,
    )
    panel.scatter(
        *Q_2d[i], color=color, marker="^", s=55,
        edgecolors="black", linewidths=0.8,
        label="Query Q", zorder=4,
    )

    panel.set_title(f"Query {i}")
    panel.set_xticks(xticks)
    panel.set_yticks(yticks)
    panel.set_xlim(xlim)
    panel.set_ylim(ylim)
    panel.set_aspect("equal", adjustable="box")

    cbar = fig_attn.colorbar(
        dots, ax=panel, fraction=0.046, pad=0.03,
        format="%.1e",
    )
    cbar.ax.tick_params(labelsize=8)

for panel in axes.flat[len(query_indices):]:
    panel.set_visible(False)

axes[0, 0].legend(loc="upper right", fontsize=8)
fig_attn.savefig("layer0_qkv_attention_maps.png", dpi=300)
plt.close(fig_attn)

######### Kmeans for tSNE

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.cluster import KMeans

# 对 PCA 之前的原始 V 做 K-means，类别数 = Q 数量
n_clusters = len(Q)
kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init="auto",
).fit(V)
cluster_labels = kmeans.labels_  # shape: [Nv]

# tab20 调色板（离散色，适合聚类）
palette = plt.colormaps["tab20"].resampled(n_clusters)
cluster_colors = palette(cluster_labels)  # shape: [Nv, 4] -> 取前 3 列

fig2, ax2 = plt.subplots(figsize=(12, 12))
ax2.scatter(
    *V_2d.T,
    c=cluster_colors[:, :3],
    s=5,
    alpha=0.35,
    linewidths=0,
    label="Value Tokens V (KMeans)",
    zorder=1,
)
ax2.scatter(
    *Z_2d.T,
    c=colors,
    s=120,
    marker="o",
    edgecolors="black",
    linewidths=0.8,
    label="Outputs Z",
    zorder=3,
)
ax2.scatter(
    *Q_2d.T,
    c=colors,
    s=120,
    marker="^",
    edgecolors="black",
    linewidths=0.8,
    label="Queries Q",
    zorder=4,
)

ax2.set_xlim(-100, 100)
ax2.set_ylim(-100, 100)
ax2.set_xticks(np.arange(-100, 101, 20))
ax2.set_yticks(np.arange(-100, 101, 20))
ax2.set_aspect("equal", adjustable="box")
ax2.legend(loc="upper right", fontsize=12)
fig2.tight_layout()
fig2.savefig("layer0_qkv_tsne_kmeans.png", dpi=300, bbox_inches="tight")
plt.close(fig2)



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
