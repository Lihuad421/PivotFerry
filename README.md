# PivotFerry

**A closed-loop action-flow controller for planar contact manipulation.** It learns 16-step pushes, infers actuator lag from observations, and tests where a push can stop without losing progress.

[控制器与公式](DESIGN.md) · [训练、消融与失败案例](EXPERIMENTS.md) · [原始结果](evidence/contact) · [模型卡](MODEL.md)

机器人把 T 形块推到目标附近时，连续执行剩余动作可能又把它推出去。PivotFerry 把“选哪段动作”和“执行到哪一步”放在一起评估。每轮采样多条轨迹，重建几种可能的执行器状态，然后比较现在停下与继续推一段再停下的结果。

![左侧展示开发样例的四个时刻，右侧展示三种扰动下的独立评测](evidence/control.svg)

## 一分钟看懂一次决策

使用 Python 3.11 或 3.12。在仓库根目录安装后，回放和结果复核无需联网。

```bash
python -m pip install ".[server,test]"
pivotferry demo --out demo.html
pivotferry audit evidence/contact
pivotferry audit evidence/learning
```

用浏览器打开 `demo.html`。这段开发样例使用同一个初始姿态和扰动序列。单次采样策略在 300 步时超时，主控制器在第 107 步成功。它用来解释行为，未计入下方测试集。

若要重新仿真，在仓库根目录运行以下命令。第一条命令将[分层权重](models/flow/layers)还原为评测用的 SafeTensors 文件，逐字节核对 SHA-256，无需下载或重新训练。输出包含完整的观测、发出命令、实际执行值与重规划原因。示例 `7304` 刻意选取了主控制器失败的一次试验。

```bash
python tools/restore.py
pivotferry replay --model models/flow/policy-020000.safetensors --seed 7304 --regime switch --arms endpoint18 brake --out failure.html --trace failure.json
python -m pivotferry.recheck failure.json
```

最后一条命令会[从初始状态重放命令](pivotferry/recheck.py)。它按种子重置模拟器，按原始命令重新计算迟滞和中断，不读取模型权重。它逐帧比较两侧状态、实际动作、奖励和成功标志，并指出第一处偏差。省略文件名会复核内置的第 441 号样例。这个检查能验证轨迹与模拟器的自洽性，不能证明策略来源。不同的物理库版本也可能造成接触轨迹分歧。

## 固定模型后，控制器带来了什么

下表是 128 个配对初始状态中的成功次数。所有方法最多执行 300 步。正式评测只认环境的成功信号。

| 方法 | 无扰动 | 固定迟滞 | 变化迟滞与短时中断 |
| --- | ---: | ---: | ---: |
| 单次采样 `flow` | 64 | 59 | 52 |
| 候选中心轨迹 `medoid` | 89 | 74 | 82 |
| 终点打分 `endpoint` | 121 | 101 | 108 |
| 18 次物理初始化 `endpoint18` | 119 | 112 | 109 |
| 停止评估 `brake` | 122 | **118** | 113 |
| 加入部分逆补偿 `mixed` | **123** | 116 | **119** |

单次采样到多候选规划的增益很大。更严格的对照是 `endpoint18`，它与 `brake` 每轮初始化相同数量的模拟空间。固定迟滞下，`brake` 平均少用 **24.43 步**，配对重采样的 95% 区间为少用 11.59 至 37.14 步。该对照的成功率差异仍有不确定性。两种方法实际模拟步数也不同。[完整统计](evidence/contact/summary.json)保留了全部十种控制器、耗时与失败种子。

另外用三个训练种子，在完全不同的 64 个初始状态上做了 2,304 次复测。固定迟滞下，`brake` 与 `endpoint18` 合计成功次数相同，加入部分逆补偿后多成功 6.25 个百分点。变化迟滞下，两种停止策略都比终点评分低 2.60 个百分点。详见[分训练种子结果](EXPERIMENTS.md#4-new-starts-and-new-training-seeds)。

## 代码入口

| 路径 | 负责的问题 |
| --- | --- |
| [data.py](pivotferry/data.py) · [frames.py](pivotferry/frames.py) | 按演示回合切分，镜像增强，物体局部坐标，接触边界特征 |
| [policy.py](pivotferry/policy.py) · [train.py](pivotferry/train.py) | 带时间相关噪声的条件流匹配、同架构行为克隆、EMA、训练中断恢复 |
| [actuator.py](pivotferry/actuator.py) | 从连续两帧和上一条命令估计目标保持比例及速度 |
| [shadow.py](pivotferry/shadow.py) · [planner.py](pivotferry/planner.py) | 独立接触空间、候选截断、停止对照、多假设打分 |
| [control.py](pivotferry/control.py) | 预测状态与实测位置分歧时提前重规划 |
| [study.py](pivotferry/study.py) · [audit.py](pivotferry/audit.py) | 固定起点、顺序打乱、SQLite 逐回合提交、CSV 独立复核 |
| [session.py](pivotferry/session.py) · [api.py](pivotferry/api.py) | 并发限制、会话过期、单步重试、失败回滚 |

## 从原始演示开始训练

```bash
pivotferry data
pivotferry --threads 3 train --out runs/models/flow --recipe flow
pivotferry study --models runs/models --out runs/contact
python -m pytest -q
```

`data` 从 [Diffusion Policy 官方训练数据站](https://diffusion-policy.cs.columbia.edu/data/training/) 获取带固定校验值的 PushT 演示。学习任务使用 206 条演示中的 180 条训练、26 条验证。再现所有消融与多次独立训练见[实验协议](EXPERIMENTS.md)。

## 本机仿真控制接口

```bash
python tools/restore.py
pivotferry serve --model models/flow/policy-020000.safetensors --port 8025
```

在 `http://127.0.0.1:8025/docs` 查看交互接口。先向 `POST /v1/episodes` 发送 `{"seed":441}`，再向 `POST /v1/episodes/{id}/step` 逐帧提交 `tick` 与 `state`。第一帧从 0 开始，五个值依次为推杆 x、y，物体参考点 x、y，以及弧度角。同一帧的相同重试返回已提交的命令。跳帧或改写同一帧会得到 409。会话只在一个进程内有效。

## 适用范围与署名

只评测了 [gym-pusht](https://pypi.org/project/gym-pusht/) 的二维状态输入。控制器知道近似几何与伺服模型。它没有视觉感知、硬件限位、安全停机认证或真机验证。请勿直接连接真实执行器。

实现从空目录编写，开发过程有 AI 编程工具辅助。已有工作、外部数据与这套停止评估方法的关系见[设计说明](DESIGN.md#references)。[MIT](LICENSE) 覆盖自编代码。第三方数据与依赖沿用各自许可。
