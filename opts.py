"""Command-line options shared by EXTRA training and evaluation."""

import argparse


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_opts():
    parser = argparse.ArgumentParser(description="Train or evaluate EXTRA")

    data = parser.add_argument_group("data")
    data.add_argument(
        "--datasetName",
        choices=("mosi", "mosei"),
        default="mosi",
    )
    data.add_argument("--dataPath", default=None)
    data.add_argument("--seq_lens", type=int, nargs=3, default=[50, 50, 50])
    data.add_argument("--num_workers", type=int, default=8)
    data.add_argument("--train_mode", default="regression")
    data.add_argument("--text_bert", default="text_bert")
    data.add_argument("--use_bert", type=parse_bool, default=True)
    data.add_argument("--need_truncated", type=parse_bool, default=True)
    data.add_argument("--need_data_aligned", type=parse_bool, default=True)
    data.add_argument("--need_normalize", type=parse_bool, default=False)

    model = parser.add_argument_group("model")
    model.add_argument("--fusion_layer_depth", type=int, default=None)
    model.add_argument("--dropout", type=float, default=0.0)
    model.add_argument("--num_experts", type=int, default=5)
    model.add_argument("--top_k", type=int, default=3)
    model.add_argument("--capacity_factor", type=float, default=1.0)
    model.add_argument(
        "--mods",
        choices=("T", "A", "V", "TA", "TV", "AV", "TAV"),
        default="TAV",
    )
    model.add_argument("--exp", choices=(0, 1), type=int, default=1)
    model.add_argument("--ea", choices=("cross", "linear"), default="cross")
    model.add_argument("--ta", choices=("av", "concat", "mamba", "tca"), default="av")
    model.add_argument("--fusion", choices=("smoe", "transformer"), default="smoe")
    model.add_argument("--gate", choices=(0, 1), type=int, default=1)
    model.add_argument("--bert_pretrained", default="./pretrained_model")

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", type=int, default=0)
    runtime.add_argument("--seed", type=int, default=16)
    runtime.add_argument("--batch_size", type=int, default=64)
    runtime.add_argument("--n_epochs", type=int, default=200)
    runtime.add_argument("--patience", type=int, default=20)
    runtime.add_argument("--lr", type=float, default=1e-4)
    runtime.add_argument("--weight_decay", type=float, default=1e-4)
    runtime.add_argument("--is_test", choices=(0, 1), type=int, default=1)
    runtime.add_argument("--project_name", default="EXTRA_Demo")
    runtime.add_argument("--models_save_root", default="./checkpoint")
    runtime.add_argument("--test_checkpoint", default=None)
    runtime.add_argument("--result_txtPath", default="./results.txt")
    runtime.add_argument("--note", default="EXTRA")

    return parser.parse_args()
