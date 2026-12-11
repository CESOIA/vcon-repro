Forest plots of the ablations (analysis/ablation_figures.py): four figures, each a grid of 3 columns (models) x blocks; one pgfplots axis
per (block, model). axes.csv lists figure, block, model.
  figA: weak   = ViT SVD-LLM v2 0.85 / BERT FLAP 0.90 / Qwen FLAP 0.70: warm-up, Q, blending rule (VCON vs stochastic swapping), schedule of alpha
  figB: lr     = same cells, lr value, std and VCON;  lr_kd = same cells, lr value, KD+act (no VCON) and KD+VCON (with VCON)
  figC: wanda  = Wanda 0.85 / 0.90 / 0.85: lr scheduling (std, VCON) and iterative pruning;  wanda_kd = lr scheduling, KD+act (no VCON) and KD+VCON (with VCON)
  figD: level  = Wanda at several levels (compression level)
Every ablation also lists the main-protocol configuration (std, VCON, lr x1, Q x1, linear beta, constant lr + EMA).
Values: test metric at the best validation step, mean and sample std over seeds (n_seeds). Accuracy (%) for ViT/BERT, WikiText-2 perplexity for Qwen.
Ablation runs only: the main results table is generated elsewhere (analysis/main_table.py).

axes.csv                   (col sep=comma) figure, block, model, method (title of the axis; ',' -> ';'), xmin/xmax (suggested x range), ymin/ymax.
rows_<block>.csv           (col sep=comma) y, label (line breaks written as '\\'; use yticklabel style={align=right})). y grows downwards: y dir=reverse.
groups_<block>.csv         (col sep=comma) ylo, yhi, ymid, group: ablation title (or KD arm), to write left of its rows (e.g. a node at
                           (rel axis cs:-0.5, ymid)) with a vertical bracket from ylo-0.35 to yhi+0.35.
<block>_<model>_vcon.dat   (space separated) y mean std n_seeds arm  -> arms with VCON (filled marker, model color)
<block>_<model>_novcon.dat                                         -> arms without VCON (hollow gray marker)
Empty files = ablation still running (rows are already in rows_<block>.csv).

Example (block weak, ViT; take xmin/xmax/ymax from axes.csv):
  \pgfplotstableread[col sep=comma]{rows_weak.csv}\rowsweak
  \begin{axis}[y dir=reverse, ymin=-0.6, ymax=<ymax>, xmin=<xmin>, xmax=<xmax>, title={\textit{SVD-LLM v2, 0.85}},
               ytick=data, yticklabels from table={\rowsweak}{label}, yticklabel style={align=right, font=\tiny},
               xmajorgrids, width=4cm, height=6cm]
    \addplot[draw=none] table[x expr=<xmin>, y=y, col sep=comma] {rows_weak.csv};  % one y tick per row
    \addplot[only marks, mark=*, blue, error bars/.cd, x dir=both, x explicit] table[x=mean, y=y, x error=std] {weak_vit_s16_vcon.dat};
    \addplot[only marks, mark=o, gray, error bars/.cd, x dir=both, x explicit] table[x=mean, y=y, x error=std] {weak_vit_s16_novcon.dat};
  \end{axis}
Small legend ("no VCON", "with VCON") outside the plots, top left (above the row labels of the first ViT axis);
figB lr_kd and figC wanda_kd have their own legend in the same position: hollow gray = KD+act, filled = KD+VCON.
