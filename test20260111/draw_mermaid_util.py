import os

def draw_mermaid(app, file_path):
    """存储流程图至.md文件"""
    mermaid_code = app.get_graph().draw_mermaid().replace('&nbsp;', ' ')
    print(mermaid_code)

    filedir, filename = os.path.split(file_path)
    md_name = filename.split(".")[0] + '.md'
    md_full_path = os.path.join(filedir, md_name)
    # --- 运行测试 ---
    with open(md_full_path, "w") as f:
        f.write(f'#{filename}流程图\n')
        f.write('``` mermaid\n')
        f.write(mermaid_code)


if __name__ == "__main__":
    from agent101 import app
    print(draw_mermaid(app, __file__))


