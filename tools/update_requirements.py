#!/usr/bin/env python3
"""
自动更新 requirements 文件中的版本号，使其与当前环境保持一致。

示例：
    python tools/update_requirements.py \
        --base requirements-ubuntu.txt \
        --output requirements-ubuntu-updated.txt
"""

import argparse
import pkg_resources
import re
from pathlib import Path

def load_installed_packages():
    """获取当前环境中安装的所有包及版本号"""
    installed = {}
    for dist in pkg_resources.working_set:
        name = dist.project_name.lower().replace("_", "-")
        installed[name] = dist.version
    return installed

def update_requirements(base_path, output_path, installed):
    output_lines = []
    pkg_pattern = re.compile(r"^\s*([a-zA-Z0-9._-]+)(?:\[.*?\])?(?:==|>=|<=|>|<|~=)?")
    base_lines = Path(base_path).read_text().splitlines()

    for line in base_lines:
        stripped = line.strip()

        # 保留注释和空行
        if not stripped or stripped.startswith("#"):
            output_lines.append(line)
            continue

        match = pkg_pattern.match(stripped)
        if match:
            pkg = match.group(1).lower().replace("_", "-")
            version = installed.get(pkg)

            if version:
                new_line = f"{pkg}=={version}"
                output_lines.append(new_line)
            else:
                # 当前环境未找到 → 原样保留
                output_lines.append(line)
        else:
            output_lines.append(line)

    Path(output_path).write_text("\n".join(output_lines) + "\n")
    print(f"✅ 已生成更新后的 {output_path} 文件。")

def main():
    parser = argparse.ArgumentParser(description="自动更新 requirements 文件版本号")
    parser.add_argument("--base", required=True, help="原始 requirements 文件路径")
    parser.add_argument("--output", required=True, help="输出文件路径")
    args = parser.parse_args()

    installed = load_installed_packages()
    update_requirements(args.base, args.output, installed)

if __name__ == "__main__":
    main()