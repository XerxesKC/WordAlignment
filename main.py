import collections
import math
import re
import csv

# --- 1. 配置参数 ---
ITERATIONS = 5  # 迭代次数
SAMPLE_COUNT = 20  # 均匀采样 20 个句子用于展示
CORPUS_EN = "en.txt"
CORPUS_CN = "cn.txt"
NULL_TOKEN = "<NULL>"

# 输出文件名配置
FILE_M1_PROCESS = "model1_process.csv"  # Model 1 训练过程
FILE_M1_ALIGN = "model1_alignment.csv"  # Model 1 对齐结果
FILE_M2_PROCESS = "model2_process.csv"  # Model 2 训练过程
FILE_M2_ALIGN = "model2_alignment.csv"  # Model 2 对齐结果


def read_corpus(file_path, is_english=False):
    """读取并清洗语料"""
    sentences = []
    try:
        with open(file_path, 'r', encoding='utf-8') as file_in:
            for line in file_in:
                # 1. 转小写
                line = line.lower()
                # 2. 去标点
                cleaned_line = re.sub(r'[^\w\s]', ' ', line)
                words = cleaned_line.strip().split()
                if is_english:
                    words.insert(0, NULL_TOKEN)
                sentences.append(words)
    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
        return []
    return sentences


class IBMModelTracker:
    """
    追踪器：负责将训练过程写入 CSV
    """

    def __init__(self, sample_indices, en_corpus):
        self.sample_indices = sample_indices
        self.en_corpus = en_corpus
        # 锁定需要监控的英文单词
        self.monitored_words = set()
        for idx in sample_indices:
            for w in en_corpus[idx]:
                if w != NULL_TOKEN and not w.isdigit():
                    self.monitored_words.add(w)

    def init_csv(self, filename):
        """初始化一个 CSV 文件头"""
        with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(["Iteration", "En_Word", "Top1_Cn", "Prob1", "Top2_Cn", "Prob2", "Top3_Cn", "Prob3"])

    def log_iteration(self, filename, iteration, t_table):
        """记录当前迭代数据到指定文件"""
        # 构建反向索引以加速查找 (e -> [(f, p), ...])
        e_to_f_probs = collections.defaultdict(list)

        # 注意：这里遍历 t 表，如果语料极大，可能稍慢。
        # 优化策略：只遍历我们关心的 monitored_words
        # 但 t 的 key 是 (f, e)，反查麻烦。
        # 实测 10万句语料这里耗时在可接受范围。
        for (f, e), p in t_table.items():
            if e in self.monitored_words:
                e_to_f_probs[e].append((f, p))

        with open(filename, 'a', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            for e in sorted(list(self.monitored_words)):
                cands = e_to_f_probs.get(e, [])
                cands.sort(key=lambda x: x[1], reverse=True)
                top3 = cands[:3]

                row = [iteration, e]
                for i in range(3):
                    if i < len(top3):
                        row.extend([top3[i][0], f"{top3[i][1]:.4f}"])
                    else:
                        row.extend(["-", "0.0000"])
                writer.writerow(row)


class IBMModel1:
    def __init__(self, en_corpus, cn_corpus, tracker):
        self.en_corpus = en_corpus
        self.cn_corpus = cn_corpus
        self.tracker = tracker
        self.t = {}
        self.initial_prob = 0
        self._initialize()

    def _initialize(self):
        cn_vocab = set()
        for s in self.cn_corpus: cn_vocab.update(s)
        vocab_size = len(cn_vocab)
        self.initial_prob = 1.0 / vocab_size if vocab_size > 0 else 0

    def train(self, iterations=ITERATIONS):
        print(f"\n--- Model 1 训练开始 ---")
        # 初始化 CSV
        self.tracker.init_csv(FILE_M1_PROCESS)

        for it in range(iterations):
            count = collections.defaultdict(float)
            total = collections.defaultdict(float)
            s_total = collections.defaultdict(float)

            for k in range(len(self.en_corpus)):
                en = self.en_corpus[k]
                cn = self.cn_corpus[k]
                for f in cn:
                    s_total[f] = 0.0
                    for e in en:
                        s_total[f] += self.t.get((f, e), self.initial_prob)
                for f in cn:
                    for e in en:
                        prob = self.t.get((f, e), self.initial_prob) / s_total[f]
                        count[(f, e)] += prob
                        total[e] += prob

            self.t = {}
            for (f, e), val in count.items():
                self.t[(f, e)] = val / total[e]

            print(f"Model 1: Iter {it + 1} 完成")
            # 记录到 Model 1 的文件
            self.tracker.log_iteration(FILE_M1_PROCESS, it + 1, self.t)

        return self.t


class IBMModel2(IBMModel1):
    def __init__(self, en_corpus, cn_corpus, t_probs, tracker):
        super().__init__(en_corpus, cn_corpus, tracker)
        self.t = t_probs
        self.q = {}

    def train(self, iterations=ITERATIONS):
        print(f"\n--- Model 2 训练开始 ---")
        # 初始化 CSV
        self.tracker.init_csv(FILE_M2_PROCESS)

        for it in range(iterations):
            count = collections.defaultdict(float)
            total = collections.defaultdict(float)
            count_q = collections.defaultdict(float)
            total_q = collections.defaultdict(float)

            for k in range(len(self.en_corpus)):
                en = self.en_corpus[k]
                cn = self.cn_corpus[k]
                l = len(en) - 1
                m = len(cn)

                for i, f in enumerate(cn):
                    denom = 0.0
                    for j, e in enumerate(en):
                        p_t = self.t.get((f, e), 1e-12)
                        p_q = self.q.get((j, i, l, m), 1.0 / (l + 1))
                        denom += p_t * p_q

                    for j, e in enumerate(en):
                        p_t = self.t.get((f, e), 1e-12)
                        p_q = self.q.get((j, i, l, m), 1.0 / (l + 1))
                        delta = (p_t * p_q) / denom

                        count[(f, e)] += delta
                        total[e] += delta
                        count_q[(j, i, l, m)] += delta
                        total_q[(i, l, m)] += delta

            self.t = {}
            for (f, e), val in count.items():
                self.t[(f, e)] = val / total[e]

            self.q = {}
            for key, val in count_q.items():
                i, l, m = key[1], key[2], key[3]
                self.q[key] = val / total_q[(i, l, m)]

            print(f"Model 2: Iter {it + 1} 完成")
            # 记录到 Model 2 的文件
            self.tracker.log_iteration(FILE_M2_PROCESS, it + 1, self.t)


def save_alignment_csv(filename, model, en_data, cn_data, sample_indices):
    """保存对齐结果"""
    print(f"正在生成对齐报告: {filename} ...")
    is_model2 = hasattr(model, 'q') and model.q

    with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(["Sent_ID", "English", "Chinese", "Alignments"])

        for idx in sample_indices:
            en = en_data[idx]
            cn = cn_data[idx]
            l = len(en) - 1
            m = len(cn)

            alignments = []
            for i, f_word in enumerate(cn):
                best_prob = -1
                best_j = -1

                for j, e_word in enumerate(en):
                    p_t = model.t.get((f_word, e_word), 0)
                    if is_model2:
                        p_q = model.q.get((j, i, l, m), 1.0 / (l + 1))
                    else:
                        p_q = 1.0 / (l + 1)

                    prob = p_t * p_q
                    if prob > best_prob:
                        best_prob = prob
                        best_j = j

                if best_j == 0:
                    alignments.append(f"{f_word}->NULL")
                else:
                    alignments.append(f"{f_word}->{en[best_j]}")

            writer.writerow([idx, " ".join(en), " ".join(cn), ", ".join(alignments)])


# --- 主程序 ---
if __name__ == "__main__":
    try:
        print(f"读取数据...")
        all_en = read_corpus(CORPUS_EN, is_english=True)
        all_cn = read_corpus(CORPUS_CN, is_english=False)

        if not all_en: exit()
        min_len = min(len(all_en), len(all_cn))
        all_en = all_en[:min_len]
        all_cn = all_cn[:min_len]

        # 采样 ID
        if min_len <= SAMPLE_COUNT:
            sample_indices = range(min_len)
        else:
            step = min_len // SAMPLE_COUNT
            sample_indices = [i * step for i in range(SAMPLE_COUNT)]
        print(f"采样 ID: {sample_indices}")

        # 初始化追踪器
        tracker = IBMModelTracker(sample_indices, all_en)

        # 1. 训练 Model 1
        m1 = IBMModel1(all_en, all_cn, tracker)
        t_probs = m1.train()

        # 保存 Model 1 对齐
        save_alignment_csv(FILE_M1_ALIGN, m1, all_en, all_cn, sample_indices)

        # 2. 训练 Model 2
        m2 = IBMModel2(all_en, all_cn, t_probs, tracker)
        m2.train()

        # 保存 Model 2 对齐
        save_alignment_csv(FILE_M2_ALIGN, m2, all_en, all_cn, sample_indices)

        print("\n所有文件已生成完毕！")

    except Exception as e:
        print(f"出错: {e}")