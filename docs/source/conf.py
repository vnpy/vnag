# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from contextlib import suppress
import os
import sys

# -- Path setup --------------------------------------------------------------
# 将项目根目录添加到 sys.path，以便 autodoc 能够找到 vnag 模块
sys.path.insert(0, os.path.abspath('../..'))

# -- Project information -----------------------------------------------------
from vnag import __version__ as vnag_version
from vnag.gateways import get_gateway_class, get_gateway_names

project = 'VNAG'
copyright = '2025, VeighNa Team'
author = 'VeighNa Team'
release = vnag_version
version = vnag_version

# 先按注册表导入全部网关模块。autodoc 读取 Pydantic 模型字段后再首次导入 anthropic，
# 其 SDK 内部泛型模型重建会失败（Sphinx 9.2、myst-parser 5.2 与 pydantic 2.14 下实测复现）。
# 缺少可选依赖的网关在此跳过，仍由 autodoc 按正常导入失败报告。
for _gateway_name in get_gateway_names():
    with suppress(ImportError):
        get_gateway_class(_gateway_name)

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',           # 自动从 docstring 生成文档
    'sphinx.ext.viewcode',          # 添加源码链接
    'sphinx.ext.napoleon',          # 支持 Google/NumPy 风格 docstring
    'sphinx_copybutton',            # 代码块复制按钮
    'myst_parser',                  # Markdown 支持
]

# Markdown 配置
myst_enable_extensions = [
    "colon_fence",      # ::: 代码块
    "deflist",          # 定义列表
    "tasklist",         # 任务列表
]
myst_heading_anchors = 3

# 源文件后缀
source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

# 模板路径
templates_path = ['_templates']

# 排除的文件模式
exclude_patterns = []

# 语言设置
language = 'zh_CN'

# -- Options for HTML output -------------------------------------------------
html_theme = 'furo'
html_title = 'VNAG 文档'

# Logo 和 Favicon（如果有的话）
# html_logo = '_static/logo.png'
# html_favicon = '_static/favicon.ico'

# Furo 主题配置
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#7C3AED",      # 紫色主题，呼应项目徽章
        "color-brand-content": "#7C3AED",
    },
    "dark_css_variables": {
        "color-brand-primary": "#A78BFA",
        "color-brand-content": "#A78BFA",
    },
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/vnpy/vnag",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
}

# 静态文件路径
html_static_path = ['_static']

# -- autodoc 配置 ------------------------------------------------------------
autodoc_default_options = {
    'members': True,
    'undoc-members': False,         # 不显示无文档的成员
    'private-members': False,       # 不显示私有成员
    'special-members': '__init__',  # 只显示 __init__
    'show-inheritance': True,
    'exclude-members': 'model_config, model_fields, model_computed_fields',  # Pydantic 自动生成的类属性
}
autodoc_member_order = 'bysource'

# 类型提示写入参数说明
autodoc_typehints = 'description'
