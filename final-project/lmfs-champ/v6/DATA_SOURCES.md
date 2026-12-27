# V6 素材使用记录

## 角色图像

本轮课程研究使用 Guldasta Imraj 提交的 [AOT Characters Dataset v2](https://data.mendeley.com/datasets/fzrj2xc9rt/2)，DOI [10.17632/fzrj2xc9rt.2](https://doi.org/10.17632/fzrj2xc9rt.2)。对应研究见[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12702017/)。原库说明中的引用为 Imraj Khan, G., Anwar, H., Jan, Q., & Hussain, S. (2025). AOT: Anime Image Dataset for Character, Scene, Emotion Recognition and Beyond. Mendeley Data. [第一版 DOI](https://doi.org/10.17632/fzrj2xc9rt.1)。

数据页标示 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，随包说明限定为非商业学术研究。原作及动画画面权益属于原创作方与制作方，包括 Kodansha、Wit Studio 和 MAPPA。本项目只在内部课程实验中用于角色辨认与遮挡影响分析。禁止将原图、训练衍生图或可检索的人物表附在参赛模型里。

按元数据的角色标注固定随机种子选取 11 个类各 10 帧，经 SHA‑256 核对、整图和像素指纹检查、近重复过滤，裁切至 384×384 后产生九宫格遮挡。在本地保留源 ID 与原始哈希。图像标签来自来源元数据。两张 3090 上的教师只收到训练图、题内候选和可见格状态，不能读取金标、封存题或外部参考库。全部为单一作品的训练侧检查，不能据此宣称跨作品效果。第三方训练数据不打包进 V6 交付。

## 诗经、通用任务和队友 B2

P0、P1、P2 采用 V5 已固定的中文诗歌公共底本，继续遵守原授权与篇目隔离，只在既有训练组内构造变体。基础回放、几何、代码、ARC、谜语与图谜沿用各自 V5 训练文件的记录和来源。Qwen4 生成的变体按原题分组，不能重复计算独立题数。B2 沿用[核验报告](../v5/extra_b2/验收反馈.md)及来源说明，作为已见机制诊断。

经授权另开 P305 与 P305T 全集参数记忆实验。从独立公开底本生成完整正文背诵及片段识别篇名的训练对，排除评测题面与挖空答案。见 [P305 制备清单](pools/p305/manifest.json)和[覆盖统计](pools/p305/coverage.json)。全集组只能报告已见正文的闭卷召回，单列 Dev 分数。原篇目隔离的模型和结果保留。既有内部复核对全集组移除十道诗经题，六科共六十题，不能冒充独立盲评。模型运行时不附带正文、篇名表或检索工具。
