from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class BenchmarkGenerationMode:
    mode_id: str
    label: str
    description: str
    script_path: Optional[Path]


@dataclass(frozen=True)
class BenchmarkDataset:
    bench_type: str
    scenario: str
    dataset_id: str
    label: str
    description: str
    root_dir: Path
    raw_dir: Path
    raw_path: Path
    acc_source_dir: Path
    aisbench_dataset_dir: str
    bench_dataset_name_perf: str
    bench_dataset_name_acc: str
    generation_modes: Dict[str, BenchmarkGenerationMode]
    default_generation_mode: str
    supports_bench_types: List[str]
    acc_tools_dir: Optional[Path] = None
    aisbench_config_script_name: Optional[str] = None
    fixed_parquet_path: Optional[str] = None

    def benchmark_dataset_name(self, bench_type: str) -> str:
        return self.bench_dataset_name_perf if bench_type == "perf" else self.bench_dataset_name_acc

CONTAINER_AISBENCH_ROOT = Path("/app/inference_shared/aisbench")
REPO_AISBENCH_ROOT = Path(__file__).resolve().parents[3] / "shared" / "aisbench"


def _resolve_aisbench_root() -> Path:
    for candidate in (CONTAINER_AISBENCH_ROOT, REPO_AISBENCH_ROOT):
        if candidate.exists():
            return candidate
    return REPO_AISBENCH_ROOT


AISBENCH_ROOT = _resolve_aisbench_root()


def _normalize_id(value: Any) -> str:
    return str(value or "").strip().lower()


def resolve_catalog_root(bench_type: Any, scenario: Any, dataset_id: Any) -> Path:
    normalized_bench_type = _normalize_id(bench_type)
    normalized_scenario = _normalize_id(scenario)
    normalized_dataset_id = _normalize_id(dataset_id)

    if not normalized_bench_type:
        raise ValueError("benchType is required")
    if not normalized_dataset_id:
        raise ValueError("datasetId is required")

    root = AISBENCH_ROOT / normalized_bench_type
    if normalized_scenario:
        root = root / normalized_scenario
    return root / normalized_dataset_id


PREFIX_CACHE_ROOT = resolve_catalog_root("perf", "fixed", "prefix_cache")
GPQA_ROOT = resolve_catalog_root("acc", "", "gpqa")
AIME2025_ROOT = resolve_catalog_root("acc", "", "aime2025")
AIME2026_ROOT = resolve_catalog_root("acc", "", "aime2026")
GSM8K_ACC_ROOT = resolve_catalog_root("acc", "", "gsm8k")
LIVECODEBENCH_ROOT = resolve_catalog_root("acc", "", "livecodebench")
_TEXTVQA_RESERVED_ROOT = resolve_catalog_root("perf", "multimodal", "textvqa")
MMMU_ROOT = resolve_catalog_root("acc", "multimodal", "mmmu")
MMMU_PRO_ROOT = resolve_catalog_root("acc", "multimodal", "mmmu_pro")
# SWE-Bench Harbor 版：数据集目录保持上游下载包的原生名称（零改名契约），
# 执行主机按官方资源表下载即命中，无需任何目录适配：
#   全量：OBS https://aisbench.obs.cn-north-4.myhuaweicloud.com/datasets/
#         harbor_adapt_datasets/swebench-{verified,multilingual}-offline.zip
#         （解压即得同名顶层目录，任务目录为其直接子项）
#   mini：git clone https://modelers.cn/AISBench/SWE-Bench_Verified_mini.git
#         git clone https://modelers.cn/AISBench/SWE-Bench_Multilingual_mini.git
#         （仓库内 harbor_adapt_* 文件夹即 Harbor 格式数据集，任务目录为其直接子项）
# mini 子集为固定种子采样（Verified 0.05≈25 条；Multilingual 0.05/0.10/0.20 ≈ 15/30/60 条）。
SWE_BENCH_VERIFIED_ROOT = Path("/home/jiguang/inference/swebench-verified-offline")
SWE_BENCH_VERIFIED_MINI_ROOT = Path(
    "/home/jiguang/inference/SWE-Bench_Verified_mini/harbor_adapt_swebench_verified_selected_0.05"
)
SWE_BENCH_MULTILINGUAL_ROOT = Path("/home/jiguang/inference/swebench-multilingual-offline")
SWE_BENCH_MULTILINGUAL_MINI_005_ROOT = Path(
    "/home/jiguang/inference/SWE-Bench_Multilingual_mini/harbor_adapt_SWE-Bench_Multilingual_selected_0.05"
)
SWE_BENCH_MULTILINGUAL_MINI_010_ROOT = Path(
    "/home/jiguang/inference/SWE-Bench_Multilingual_mini/harbor_adapt_SWE-Bench_Multilingual_selected_0.10"
)
SWE_BENCH_MULTILINGUAL_MINI_020_ROOT = Path(
    "/home/jiguang/inference/SWE-Bench_Multilingual_mini/harbor_adapt_SWE-Bench_Multilingual_selected_0.20"
)
TERMINAL_BENCH_2_ROOT = Path("/home/jiguang/inference/terminal-bench-2")
TERMINAL_BENCH_2_MINI_010_ROOT = Path("/home/jiguang/inference/terminal-bench-2-offline-mini/terminal-bench-2-offline-selected_0.10")
TERMINAL_BENCH_2_MINI_014_ROOT = Path("/home/jiguang/inference/terminal-bench-2-offline-mini/terminal-bench-2-offline-selected_0.14")
TERMINAL_BENCH_2_MINI_020_ROOT = Path("/home/jiguang/inference/terminal-bench-2-offline-mini/terminal-bench-2-offline-selected_0.20")
TERMINAL_BENCH_2_1_ROOT = Path("/home/jiguang/inference/terminal-bench-2-1/tasks")
TERMINAL_BENCH_2_1_MINI_010_ROOT = Path(
    "/home/jiguang/inference/terminal-bench-2-1-mini/terminal-bench-2-1-offline-selected_0.10"
)
TERMINAL_BENCH_2_1_MINI_020_ROOT = Path(
    "/home/jiguang/inference/terminal-bench-2-1-mini/terminal-bench-2-1-offline-selected_0.20"
)
TERMINAL_BENCH_2_1_MINI_025_ROOT = Path(
    "/home/jiguang/inference/terminal-bench-2-1-mini/terminal-bench-2-1-offline-selected_0.25"
)
# DeepSWE（Harbor 格式 Agent 基准，113 个长周期软件工程任务）。
# 根目录必须是“包含任务目录（task.toml）”的目录，即上游仓库的 tasks/ 目录内容
# （与 Terminal-Bench 的 terminal-bench-2-1/tasks 先例一致；上游原生布局任务
# 就嵌套在 tasks/ 子目录下，tasks/ 内另有 manifest.json/dataset.toml 等元数据文件）。
# 目录名保持上游原生（零改名契约）：全量为 git clone AISBench/deep-swe
# （github 直连 wiki 地址，经代理下载）；mini 为 git clone
# https://modelers.cn/AISBench/DeepSWE-mini.git（deepswe-selected_0.20/tasks）。
# 任务镜像当前仅支持 x86_64（Debian 12），后端预检会拒绝非 x86_64 宿主机。
DEEPSWE_ROOT = Path("/home/jiguang/inference/deep-swe/tasks")
DEEPSWE_MINI_ROOT = Path(
    "/home/jiguang/inference/DeepSWE-mini/deepswe-selected_0.20/tasks"
)

# Harbor 家族数据集自动下载配方：执行主机上根目录缺失时按此自动拉取。
# 契约：
# - 目录名与上游下载包原生名完全一致（零改名），下载完成即命中 catalog 根路径；
# - zip_download：curl 拉取 zip → python3 zipfile 解压 → 顶层目录原子落位
#   （会话容器无 unzip 二进制）；
# - git_clone：git clone --depth 1 到仓库原生目录名，根 = target_dir_name/subpath，
#   同一仓库的多个 mini 根共享一次克隆（锁内二次存在性检查去重）；
# - 源 URL 均为指导 wiki（AISBench agent_benchmark 文档）推荐原始地址。
#   github 仓库需经代理访问（会话容器网络直连 github.com 不通）：下载命令
#   使用用户自定义代理，无自定义时用平台默认代理（与 agent-deps 下载同一
#   套解析，见 tasks._build_terminalbench_proxy_config_kwargs）。
_AISBENCH_OBS_BASE = (
    "https://aisbench.obs.cn-north-4.myhuaweicloud.com/datasets/harbor_adapt_datasets"
)
_MODELERS_GIT_BASE = "https://modelers.cn/AISBench"
_GITHUB_GIT_BASE = "https://github.com/AISBench"


@dataclass(frozen=True)
class HarborDatasetAcquisition:
    """单个 Harbor 数据集根的自动下载配方。"""

    kind: str  # "zip_download" | "git_clone"
    url: str
    target_dir_name: str  # 最终落位 /home/jiguang/inference/<target_dir_name>
    subpath: str = ""  # git_clone 时数据集根 = target_dir_name/subpath


_HARBOR_DATASET_ACQUISITIONS: dict[Path, HarborDatasetAcquisition] = {
    # ── SWE-Bench（OBS zip / modelers git） ──
    SWE_BENCH_VERIFIED_ROOT: HarborDatasetAcquisition(
        kind="zip_download",
        url=f"{_AISBENCH_OBS_BASE}/swebench-verified-offline.zip",
        target_dir_name="swebench-verified-offline",
    ),
    SWE_BENCH_VERIFIED_MINI_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/SWE-Bench_Verified_mini.git",
        target_dir_name="SWE-Bench_Verified_mini",
        subpath="harbor_adapt_swebench_verified_selected_0.05",
    ),
    SWE_BENCH_MULTILINGUAL_ROOT: HarborDatasetAcquisition(
        kind="zip_download",
        url=f"{_AISBENCH_OBS_BASE}/swebench-multilingual-offline.zip",
        target_dir_name="swebench-multilingual-offline",
    ),
    SWE_BENCH_MULTILINGUAL_MINI_005_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/SWE-Bench_Multilingual_mini.git",
        target_dir_name="SWE-Bench_Multilingual_mini",
        subpath="harbor_adapt_SWE-Bench_Multilingual_selected_0.05",
    ),
    SWE_BENCH_MULTILINGUAL_MINI_010_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/SWE-Bench_Multilingual_mini.git",
        target_dir_name="SWE-Bench_Multilingual_mini",
        subpath="harbor_adapt_SWE-Bench_Multilingual_selected_0.10",
    ),
    SWE_BENCH_MULTILINGUAL_MINI_020_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/SWE-Bench_Multilingual_mini.git",
        target_dir_name="SWE-Bench_Multilingual_mini",
        subpath="harbor_adapt_SWE-Bench_Multilingual_selected_0.20",
    ),
    # ── Terminal-Bench 2.0 / 2.1（github / modelers git） ──
    TERMINAL_BENCH_2_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_GITHUB_GIT_BASE}/terminal-bench-2.git",
        target_dir_name="terminal-bench-2",
    ),
    TERMINAL_BENCH_2_MINI_010_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/terminal-bench-2-offline-mini.git",
        target_dir_name="terminal-bench-2-offline-mini",
        subpath="terminal-bench-2-offline-selected_0.10",
    ),
    TERMINAL_BENCH_2_MINI_014_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/terminal-bench-2-offline-mini.git",
        target_dir_name="terminal-bench-2-offline-mini",
        subpath="terminal-bench-2-offline-selected_0.14",
    ),
    TERMINAL_BENCH_2_MINI_020_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/terminal-bench-2-offline-mini.git",
        target_dir_name="terminal-bench-2-offline-mini",
        subpath="terminal-bench-2-offline-selected_0.20",
    ),
    TERMINAL_BENCH_2_1_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_GITHUB_GIT_BASE}/terminal-bench-2-1.git",
        target_dir_name="terminal-bench-2-1",
        subpath="tasks",
    ),
    TERMINAL_BENCH_2_1_MINI_010_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/terminal-bench-2-1-mini.git",
        target_dir_name="terminal-bench-2-1-mini",
        subpath="terminal-bench-2-1-offline-selected_0.10",
    ),
    TERMINAL_BENCH_2_1_MINI_020_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/terminal-bench-2-1-mini.git",
        target_dir_name="terminal-bench-2-1-mini",
        subpath="terminal-bench-2-1-offline-selected_0.20",
    ),
    TERMINAL_BENCH_2_1_MINI_025_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/terminal-bench-2-1-mini.git",
        target_dir_name="terminal-bench-2-1-mini",
        subpath="terminal-bench-2-1-offline-selected_0.25",
    ),
    # ── DeepSWE（github / modelers git） ──
    DEEPSWE_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_GITHUB_GIT_BASE}/deep-swe.git",
        target_dir_name="deep-swe",
        subpath="tasks",
    ),
    DEEPSWE_MINI_ROOT: HarborDatasetAcquisition(
        kind="git_clone",
        url=f"{_MODELERS_GIT_BASE}/DeepSWE-mini.git",
        target_dir_name="DeepSWE-mini",
        subpath="deepswe-selected_0.20/tasks",
    ),
}


def find_harbor_dataset_acquisition(dataset_root: Path) -> HarborDatasetAcquisition | None:
    """按数据集根路径精确匹配自动下载配方（Harbor 家族以外的根返回 None）。"""
    return _HARBOR_DATASET_ACQUISITIONS.get(Path(dataset_root))


def manual_harbor_dataset_provision_recipe(acquisition: HarborDatasetAcquisition) -> str:
    """生成供错误提示使用的等价手动部署命令（与自动逻辑同源）。"""
    if acquisition.kind == "zip_download":
        zip_name = acquisition.url.rsplit("/", 1)[-1]
        return f"curl -fO {acquisition.url} && python3 -m zipfile -e {zip_name} . && rm -f {zip_name}"
    return f"git clone --depth 1 {acquisition.url}"

_GPQA_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据集直拷",
        description="高难度科学多选问答数据集（生物/物理/化学）",
        script_path=None,
    ),
}

_AIME2025_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据集直拷",
        description="AIME 2025 数学竞赛题集（精度测试）",
        script_path=None,
    ),
}

_AIME2026_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据集直拷",
        description="AIME 2026 数学竞赛题集（精度测试）",
        script_path=None,
    ),
}

_LIVECODEBENCH_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据集直拷",
        description="LiveCodeBench 代码生成数据集（精度测试）",
        script_path=None,
    ),
}

_TEXTVQA_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据集直拷",
        description="TextVQA 多模态性能测试数据集。",
        script_path=None,
    ),
}

_MMMU_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据",
        description="用户自行提供数据集路径",
        script_path=None,
    ),
}

_MMMU_PRO_GENERATION_MODES: dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据",
        description="用户自行提供数据集路径（目录需包含 MMMU_Pro_10c.tsv）",
        script_path=None,
    ),
}

_SWEBENCH_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据",
        description="SWE-Bench 代码评测数据集（Harbor Agent 格式，任务目录预置于服务器）",
        script_path=None,
    ),
}

_TERMINALBENCH_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据",
        description="Terminal-Bench 终端命令评测数据集",
        script_path=None,
    ),
}

def _make_swebench_dataset(dataset_id: str, label: str, root_dir: Path) -> BenchmarkDataset:
    """SWE-Bench Harbor Agent 形态条目（与 Terminal-Bench/DeepSWE 同构）。

    root_dir 指向执行主机上预置的 Harbor 任务目录集合（每个子目录含
    task.toml/instruction.md/environment）；历史 parquet 路径不再使用。
    """
    return BenchmarkDataset(
        bench_type="acc",
        scenario="swebench",
        dataset_id=dataset_id,
        label=label,
        description="SWE-Bench 代码评测数据集（Harbor Agent 格式，任务镜像仅 x86_64）。",
        root_dir=root_dir,
        raw_dir=root_dir,
        raw_path=root_dir,
        acc_source_dir=root_dir,
        aisbench_dataset_dir=dataset_id,
        bench_dataset_name_perf="",
        bench_dataset_name_acc=dataset_id,
        generation_modes=_SWEBENCH_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc", "agent"],
    )

_DEEPSWE_GENERATION_MODES: Dict[str, BenchmarkGenerationMode] = {
    "raw_copy": BenchmarkGenerationMode(
        mode_id="raw_copy",
        label="原始数据",
        description="DeepSWE 长周期软件工程任务数据集（Harbor 格式）",
        script_path=None,
    ),
}


def _make_terminalbench_dataset(dataset_id: str, label: str, root_dir: Path) -> BenchmarkDataset:
    return BenchmarkDataset(
        bench_type="acc",
        scenario="terminalbench",
        dataset_id=dataset_id,
        label=label,
        description="Terminal-Bench 终端命令评测数据集。",
        root_dir=root_dir,
        raw_dir=root_dir,
        raw_path=root_dir,
        acc_source_dir=root_dir,
        aisbench_dataset_dir=dataset_id,
        bench_dataset_name_perf="",
        bench_dataset_name_acc=dataset_id,
        generation_modes=_TERMINALBENCH_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc", "agent"],
    )


def _make_deepswe_dataset(dataset_id: str, label: str, root_dir: Path) -> BenchmarkDataset:
    return BenchmarkDataset(
        bench_type="acc",
        scenario="deepswe",
        dataset_id=dataset_id,
        label=label,
        description="DeepSWE 长周期软件工程任务数据集（Harbor Agent 格式，任务镜像仅 x86_64）。",
        root_dir=root_dir,
        raw_dir=root_dir,
        raw_path=root_dir,
        acc_source_dir=root_dir,
        aisbench_dataset_dir=dataset_id,
        bench_dataset_name_perf="",
        bench_dataset_name_acc=dataset_id,
        generation_modes=_DEEPSWE_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc", "agent"],
    )


_DATASETS: Dict[str, BenchmarkDataset] = {
    "gsm8k": BenchmarkDataset(
        bench_type="perf",
        scenario="fixed",
        dataset_id="gsm8k",
        label="GSM8K",
        description="数学推理数据集（当前默认）。",
        root_dir=PREFIX_CACHE_ROOT,
        raw_dir=PREFIX_CACHE_ROOT / "raw",
        raw_path=PREFIX_CACHE_ROOT / "raw" / "GSM8K.jsonl",
        acc_source_dir=PREFIX_CACHE_ROOT / "raw",
        aisbench_dataset_dir="gsm8k",
        bench_dataset_name_perf="gsm8k_gen_0_shot_cot_str_perf",
        bench_dataset_name_acc="gsm8k",
        generation_modes={
            "prefix_cache": BenchmarkGenerationMode(
                mode_id="prefix_cache",
                label="gsm8k",
                description="使用 prefix cache 数据构造方式执行性能测试",
                script_path=None,
            ),
        },
        default_generation_mode="prefix_cache",
        supports_bench_types=["perf"],
    ),
    "gpqa": BenchmarkDataset(
        bench_type="acc",
        scenario="",
        dataset_id="gpqa",
        label="GPQA",
        description="精度测试数据集。",
        root_dir=GPQA_ROOT,
        raw_dir=GPQA_ROOT / "raw",
        raw_path=GPQA_ROOT / "raw",
        acc_source_dir=GPQA_ROOT / "raw",
        aisbench_dataset_dir="gpqa",
        bench_dataset_name_perf="gpqa_gen_0_shot_cot_chat_prompt",
        bench_dataset_name_acc="gpqa_gen_0_shot_cot_chat_prompt",
        generation_modes=_GPQA_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "aime2025": BenchmarkDataset(
        bench_type="acc",
        scenario="",
        dataset_id="aime2025",
        label="AIME2025",
        description="精度测试数据集。",
        root_dir=AIME2025_ROOT,
        raw_dir=AIME2025_ROOT / "raw",
        raw_path=AIME2025_ROOT / "raw",
        acc_source_dir=AIME2025_ROOT / "raw",
        aisbench_dataset_dir="aime2025",
        bench_dataset_name_perf="aime2025_gen_0_shot_chat_prompt",
        bench_dataset_name_acc="aime2025_gen_0_shot_chat_prompt",
        generation_modes=_AIME2025_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "aime2026": BenchmarkDataset(
        bench_type="acc",
        scenario="",
        dataset_id="aime2026",
        label="AIME2026",
        description="精度测试数据集。",
        root_dir=AIME2026_ROOT,
        raw_dir=AIME2026_ROOT / "raw",
        raw_path=AIME2026_ROOT / "raw",
        acc_source_dir=AIME2026_ROOT / "raw",
        acc_tools_dir=AIME2026_ROOT / "tools",
        aisbench_config_script_name="aime2026_gen_0_shot_chat_prompt.py",
        aisbench_dataset_dir="aime2026",
        bench_dataset_name_perf="aime2026_gen_0_shot_chat_prompt",
        bench_dataset_name_acc="aime2026_gen_0_shot_chat_prompt",
        generation_modes=_AIME2026_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "gsm8k_acc": BenchmarkDataset(
        bench_type="acc",
        scenario="",
        dataset_id="gsm8k_acc",
        label="GSM8K",
        description="精度测试数据集。",
        root_dir=GSM8K_ACC_ROOT,
        raw_dir=GSM8K_ACC_ROOT / "raw",
        raw_path=GSM8K_ACC_ROOT / "raw",
        acc_source_dir=GSM8K_ACC_ROOT / "raw",
        aisbench_dataset_dir="gsm8k",
        bench_dataset_name_perf="gsm8k_gen_0_shot_cot_str_perf",
        bench_dataset_name_acc="gsm8k_gen_0_shot_cot_chat_prompt",
        generation_modes=_GPQA_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "livecodebench": BenchmarkDataset(
        bench_type="acc",
        scenario="",
        dataset_id="livecodebench",
        label="LiveCodeBench",
        description="精度测试数据集。",
        root_dir=LIVECODEBENCH_ROOT,
        raw_dir=LIVECODEBENCH_ROOT / "raw",
        raw_path=LIVECODEBENCH_ROOT / "raw",
        acc_source_dir=LIVECODEBENCH_ROOT / "raw",
        aisbench_dataset_dir="code_generation_lite",
        bench_dataset_name_perf="livecodebench_code_generate_lite_gen_0_shot_chat",
        bench_dataset_name_acc="livecodebench_code_generate_lite_gen_0_shot_chat",
        generation_modes=_LIVECODEBENCH_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "textvqa": BenchmarkDataset(
        bench_type="perf",
        scenario="multimodal",
        dataset_id="textvqa",
        label="TextVQA",
        description="多模态数据集。",
        root_dir=_TEXTVQA_RESERVED_ROOT,
        raw_dir=_TEXTVQA_RESERVED_ROOT / "raw",
        raw_path=_TEXTVQA_RESERVED_ROOT / "raw",
        acc_source_dir=_TEXTVQA_RESERVED_ROOT / "raw",
        aisbench_dataset_dir="textvqa_val",
        bench_dataset_name_perf="textvqa_gen_base64",
        bench_dataset_name_acc="textvqa_gen",
        generation_modes=_TEXTVQA_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["perf", "acc"],
    ),
    "mmmu": BenchmarkDataset(
        bench_type="acc",
        scenario="multimodal",
        dataset_id="mmmu",
        label="MMMU",
        description="面向大学水平的跨学科图文推理评测集",
        root_dir=MMMU_ROOT,
        raw_dir=MMMU_ROOT / "raw",
        raw_path=MMMU_ROOT / "raw",
        acc_source_dir=MMMU_ROOT / "raw",
        aisbench_dataset_dir="mmmu",
        bench_dataset_name_perf="",
        bench_dataset_name_acc="mmmu_gen",
        generation_modes=_MMMU_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "mmmu_pro": BenchmarkDataset(
        bench_type="acc",
        scenario="multimodal",
        dataset_id="mmmu_pro",
        label="MMMU-Pro",
        description="MMMU 加强版（10 选项）跨学科图文推理评测集，CoT 口径，与平台 MMMU 的逐步推理提示一致",
        root_dir=MMMU_PRO_ROOT,
        raw_dir=MMMU_PRO_ROOT / "raw",
        raw_path=MMMU_PRO_ROOT / "raw",
        acc_source_dir=MMMU_PRO_ROOT / "raw",
        aisbench_dataset_dir="mmmu_pro",
        bench_dataset_name_perf="",
        # ais_bench 源码自带 4 个变体（options10 / options10_cot / vision /
        # vision_cot）；平台接标准全量 CoT 版，与 mmmu_gen 的提示词口径对齐。
        bench_dataset_name_acc="mmmu_pro_options10_cot_gen",
        generation_modes=_MMMU_PRO_GENERATION_MODES,
        default_generation_mode="raw_copy",
        supports_bench_types=["acc"],
    ),
    "swe_bench_verified": _make_swebench_dataset(
        "swe_bench_verified",
        "SWE-Bench Verified",
        SWE_BENCH_VERIFIED_ROOT,
    ),
    "swe_bench_verified_mini": _make_swebench_dataset(
        "swe_bench_verified_mini",
        "SWE-Bench Verified-mini",
        SWE_BENCH_VERIFIED_MINI_ROOT,
    ),
    "swe_bench_multilingual": _make_swebench_dataset(
        "swe_bench_multilingual",
        "SWE-Bench Multilingual",
        SWE_BENCH_MULTILINGUAL_ROOT,
    ),
    "swe_bench_multilingual_mini_005": _make_swebench_dataset(
        "swe_bench_multilingual_mini_005",
        "SWE-Bench Multilingual-mini-0.05",
        SWE_BENCH_MULTILINGUAL_MINI_005_ROOT,
    ),
    "swe_bench_multilingual_mini_010": _make_swebench_dataset(
        "swe_bench_multilingual_mini_010",
        "SWE-Bench Multilingual-mini-0.10",
        SWE_BENCH_MULTILINGUAL_MINI_010_ROOT,
    ),
    "swe_bench_multilingual_mini_020": _make_swebench_dataset(
        "swe_bench_multilingual_mini_020",
        "SWE-Bench Multilingual-mini-0.20",
        SWE_BENCH_MULTILINGUAL_MINI_020_ROOT,
    ),
    "terminal_bench_2": _make_terminalbench_dataset(
        "terminal_bench_2",
        "Terminal-Bench-2.0",
        TERMINAL_BENCH_2_ROOT,
    ),
    "terminal_bench_2_mini_010": _make_terminalbench_dataset(
        "terminal_bench_2_mini_010",
        "Terminal-Bench-2.0-mini-0.10",
        TERMINAL_BENCH_2_MINI_010_ROOT,
    ),
    "terminal_bench_2_mini_014": _make_terminalbench_dataset(
        "terminal_bench_2_mini_014",
        "Terminal-Bench-2.0-mini-0.14",
        TERMINAL_BENCH_2_MINI_014_ROOT,
    ),
    "terminal_bench_2_mini_020": _make_terminalbench_dataset(
        "terminal_bench_2_mini_020",
        "Terminal-Bench-2.0-mini-0.20",
        TERMINAL_BENCH_2_MINI_020_ROOT,
    ),
    "terminal_bench_2_1": _make_terminalbench_dataset(
        "terminal_bench_2_1",
        "Terminal-Bench-2.1",
        TERMINAL_BENCH_2_1_ROOT,
    ),
    "terminal_bench_2_1_mini_010": _make_terminalbench_dataset(
        "terminal_bench_2_1_mini_010",
        "Terminal-Bench-2.1-mini-0.10",
        TERMINAL_BENCH_2_1_MINI_010_ROOT,
    ),
    "terminal_bench_2_1_mini_020": _make_terminalbench_dataset(
        "terminal_bench_2_1_mini_020",
        "Terminal-Bench-2.1-mini-0.20",
        TERMINAL_BENCH_2_1_MINI_020_ROOT,
    ),
    "terminal_bench_2_1_mini_025": _make_terminalbench_dataset(
        "terminal_bench_2_1_mini_025",
        "Terminal-Bench-2.1-mini-0.25",
        TERMINAL_BENCH_2_1_MINI_025_ROOT,
    ),
    "deep_swe": _make_deepswe_dataset(
        "deep_swe",
        "DeepSWE",
        DEEPSWE_ROOT,
    ),
    "deep_swe_mini": _make_deepswe_dataset(
        "deep_swe_mini",
        "DeepSWE-mini",
        DEEPSWE_MINI_ROOT,
    ),
}


def get_benchmark_dataset(dataset_id: Any) -> Optional[BenchmarkDataset]:
    """Look up a catalog dataset by its machine ``dataset_id``.

    供结果解析等下游按 ID 取 ``scenario``（agent 家族的权威判据），
    避免 caller 各自用关键字猜测家族归属。
    """
    normalized = _normalize_id(dataset_id)
    if not normalized:
        return None
    return _DATASETS.get(normalized)


def list_benchmark_options() -> Dict[str, Any]:
    datasets_payload: List[Dict[str, Any]] = []

    for dataset in _DATASETS.values():
        generation_modes_payload: List[Dict[str, Any]] = []
        for mode in dataset.generation_modes.values():
            generation_modes_payload.append(
                {
                    "modeId": mode.mode_id,
                    "label": mode.label,
                    "description": mode.description,
                }
            )

        datasets_payload.append(
            {
                "datasetId": dataset.dataset_id,
                "scenario": dataset.scenario,
                "label": dataset.label,
                "description": dataset.description,
                "generationModes": generation_modes_payload,
                "defaultGenerationMode": dataset.default_generation_mode,
                "supportsBenchTypes": dataset.supports_bench_types,
            }
        )

    default_dataset = next(iter(_DATASETS.values()), None)
    return {
        "datasets": datasets_payload,
        "defaults": {
            "datasetId": default_dataset.dataset_id if default_dataset else "",
            "generationMode": default_dataset.default_generation_mode if default_dataset else "",
        },
    }


def list_optix_benchmark_options() -> Dict[str, Any]:
    """Text perf datasets only — no accuracy/multimodal for Optix v1."""
    full = list_benchmark_options()
    datasets = []
    for item in full.get("datasets") or []:
        types = [str(t).lower() for t in (item.get("supportsBenchTypes") or [])]
        scenario = str(item.get("scenario") or "").strip().lower()
        if "perf" not in types:
            continue
        if scenario == "multimodal" or "multimodal" in types:
            continue
        datasets.append(item)
    default_id = datasets[0]["datasetId"] if datasets else ""
    default_mode = datasets[0]["defaultGenerationMode"] if datasets else ""
    return {
        "datasets": datasets,
        "defaults": {"datasetId": default_id, "generationMode": default_mode},
    }


def resolve_dataset_and_mode(dataset_id: Any, generation_mode: Any) -> Tuple[BenchmarkDataset, BenchmarkGenerationMode]:
    normalized_dataset_id = _normalize_id(dataset_id)
    if not normalized_dataset_id:
        raise ValueError("datasetId is required")

    dataset = _DATASETS.get(normalized_dataset_id)
    if dataset is None:
        raise ValueError(f"Unsupported datasetId: {dataset_id}")

    normalized_generation_mode = _normalize_id(generation_mode)
    if not normalized_generation_mode:
        raise ValueError("generationMode is required")

    mode = dataset.generation_modes.get(normalized_generation_mode)
    if mode is None:
        raise ValueError(f"Unsupported generationMode: {generation_mode}")

    return dataset, mode
