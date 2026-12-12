# BGUSED

**Unsupervised Social Event Detection via Differentiable Bipartite Graph Structural Entropy**

Accepted to **AAAI 2027 · Main Track**

Xihang Meng, Hao Peng, Yiming Wang, Yanmin Liu, Kangli Zi, Li Sun, Zhifeng Hao, Kongjing Gu, and Philip S. Yu

BGUSED groups social media posts into events without requiring labeled training data or the true number of events. It connects posts through the attributes they share, such as people, places, and hashtags.

## Framework

[![BGUSED builds a weighted post–attribute graph, passes messages in both directions, and learns event assignments using reconstruction, structural entropy, and regularization losses.](assets/bgused-framework.png)](assets/bgused-framework.png)

*Figure 2 from the paper. Click the diagram to view it at full resolution.*

1. **Construct the graph.** A language model identifies attributes in each post and scores their importance. BGUSED combines these scores with semantic similarity to weight post–attribute links.
2. **Exchange messages.** Attributes aggregate information from their incident posts and pass it back to the posts. This lets posts with different wording share context.
3. **Discover events.** The model learns soft event assignments by minimizing differentiable bipartite graph structural entropy alongside link reconstruction and assignment regularization losses.

## Data

The repository includes the original arrays, daily blocks, and extracted attributes (`t2ent.pkl`). The counts below cover the daily blocks used in the paper.

| Dataset | Language | Daily blocks | Posts | Events |
| --- | --- | ---: | ---: | ---: |
| [Event2012](Event2012/) | English | 21 | 48,586 | 378 |
| [Event2018](Event2018/) | French | 16 | 50,188 | 190 |

## Quick start

Use Python 3.10 with a PyTorch build suited to your hardware. The local training setup used PyTorch 2.7.0 with CUDA 12.8. Install [torch-scatter](https://github.com/rusty1s/pytorch_scatter#installation) for the matching PyTorch and CUDA versions, then install the remaining dependencies.

~~~bash
python -m pip install numpy==2.0.1 pandas==2.3.3 scikit-learn==1.7.2 emoji==2.15.0 sentence-transformers==5.1.1 openai==2.3.0
~~~

Run the first French block from the repository root.

~~~bash
python main.py --dataset Event2018 --block_list 1
~~~

To run multiple English blocks, list their IDs after `--block_list`.

~~~bash
python main.py --dataset Event2012 --block_list 1 2 3
~~~

The supplied attribute caches let you run both examples without an API key. On the first run, Sentence Transformers downloads the text encoder if needed and saves the post embeddings for reuse. English blocks use `all-MiniLM-L6-v2` and French blocks use `distiluse-base-multilingual-cased-v1`.

## Evaluation

By default, each block runs with three randomly sampled seeds. The program prints NMI, AMI, and ARI for each seed, followed by the mean and sample standard deviation. It also reports the number of predicted events. The parameter `--_K` sets the maximum number of assignment categories. The model can use fewer categories.

To search 12 configurations on a single block, run the following command.

~~~bash
python main.py --dataset Event2018 --block_list 1 --h_values 128 256 512 --K_values 64 128 --importance_threshold_values 0 50 --search_workers 1
~~~

The search ranks configurations by mean NMI, breaking ties by mean AMI and then mean ARI. These rankings use the block's ground-truth labels for model selection.
