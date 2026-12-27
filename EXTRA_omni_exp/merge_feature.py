"""为 MOSI 或 MOSEI 的基础特征添加解释输入。"""

if __package__:
    from .build_reason_features import main
else:
    from build_reason_features import main


if __name__ == "__main__":
    main()
