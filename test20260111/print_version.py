import pkg_resources


def print_package_versions():
    """打印agent相关包的版本"""
    packages = [
        'langfuse',
        'openai',
        'instructor',
        'langgraph'
    ]

    for package in packages:
        try:
            version = pkg_resources.get_distribution(package).version
            print(f"{package}: {version}")
        except pkg_resources.DistributionNotFound:
            print(f"{package}: 未安装")
        except Exception as e:
            print(f"{package}: 获取版本时出错 - {e}")


if __name__ == "__main__":
    print_package_versions()
