import os
import sys

import torch
from tensorboardX import SummaryWriter
from tqdm import tqdm

from core.dataset import MMDataLoader
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from core.utils import AverageMeter, best_result_val, save_model, setup_seed
from model.EXTRA import EXTRA
from opts import parse_opts

DATASET_DEFAULTS = {
    "mosi": {
        "data_path": "./datasets/mosi_unaligned_50_reason.pkl",
        "fusion_layer_depth": 3,
    },
    "mosei": {
        "data_path": "./datasets/mosei_unaligned_50_reason.pkl",
        "fusion_layer_depth": 2,
    },
}


class TeeLogger:
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.file = open(log_file, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def isatty(self):
        return False

    def close(self):
        sys.stdout = self.terminal
        self.file.close()


def count_parameters(model):
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def _prepare_batch(batch, device):
    inputs = {
        "text": batch["text"].to(device),
        "audio": batch["audio"].to(device),
        "visual": batch["vision"].to(device),
        "audio_clue": batch["audio_clue_bert"].to(device),
        "visual_clue": batch["visual_clue_bert"].to(device),
        "text_clue": batch["text_clue_bert"].to(device),
    }
    labels = batch["labels"]["M"].view(-1, 1).to(device)
    return inputs, labels


def run_epoch(model, data_loader, loss_fn, metrics, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = AverageMeter()
    predictions, labels = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in data_loader:
            inputs, target = _prepare_batch(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            output = model(**inputs)
            loss = loss_fn(output, target)
            if training:
                loss.backward()
                optimizer.step()

            losses.update(loss.item(), target.size(0))
            predictions.append(output.detach().cpu())
            labels.append(target.detach().cpu())

    results = metrics(torch.cat(predictions), torch.cat(labels))
    return losses.value_avg, results


def _remove_old_checkpoints(save_path):
    if not os.path.isdir(save_path):
        return
    for file_name in os.listdir(save_path):
        if file_name.endswith(".pth"):
            os.remove(os.path.join(save_path, file_name))


def train_model(opt, device):
    if opt.seed is not None:
        setup_seed(opt.seed)

    log_path = os.path.join(".", "log", opt.project_name)
    save_path = os.path.join(
        opt.models_save_root,
        f"{opt.project_name}_seed{opt.seed}",
        opt.datasetName,
    )
    os.makedirs(log_path, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    print(f"device: {device}")
    print(f"seed: {opt.seed}")
    print(f"data: {opt.dataPath}")
    print(f"checkpoint directory: {save_path}")

    model = EXTRA(
        dataset=opt.datasetName,
        fusion_layer_depth=opt.fusion_layer_depth,
        num_experts=opt.num_experts,
        top_k=opt.top_k,
        capacity_factor=opt.capacity_factor,
        dropout=opt.dropout,
        mods=opt.mods,
        use_explanation=bool(opt.exp),
        ea=opt.ea,
        ta=opt.ta,
        fusion=opt.fusion,
        use_gate=bool(opt.gate),
        bert_pretrained=opt.bert_pretrained,
    ).to(device)
    print(f"trainable parameters: {count_parameters(model):,}")

    data_loaders = MMDataLoader(opt)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt.lr,
        weight_decay=opt.weight_decay,
    )
    scheduler = get_scheduler(optimizer, opt)
    loss_fn = torch.nn.MSELoss()
    metrics = MetricsTop().getMetics(opt.datasetName)
    writer = SummaryWriter(logdir=log_path)

    validation_history = []
    test_history = []
    best_run = None
    best_global = None
    best_validation_score = -float("inf")
    early_stop_counter = 0

    epochs = tqdm(range(1, opt.n_epochs + 1))
    for epoch in epochs:
        train_loss, _ = run_epoch(
            model, data_loaders["train"], loss_fn, metrics, device, optimizer
        )
        validation_loss, validation_metrics = run_epoch(
            model, data_loaders["valid"], loss_fn, metrics, device
        )
        if opt.is_test:
            test_loss, test_metrics = run_epoch(
                model, data_loaders["test"], loss_fn, metrics, device
            )
        else:
            test_loss, test_metrics = validation_loss, validation_metrics

        scheduler.step()
        validation_history.append(validation_metrics)
        test_history.append(test_metrics)
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("evaluate/loss", validation_loss, epoch)
        if opt.is_test:
            writer.add_scalar("test/loss", test_loss, epoch)

        metric_name = "Has0_acc_2"
        validation_score = validation_metrics[metric_name]
        if best_run is None or validation_score >= best_run["validation"][metric_name]:
            best_run = {
                "epoch": epoch,
                "validation": validation_metrics,
                "test": test_metrics,
            }

        if (
            best_global is None
            or validation_score >= best_global["validation"][metric_name]
        ):
            best_global = {
                "epoch": epoch,
                "validation": validation_metrics,
                "test": test_metrics,
            }
            best_validation_score = validation_score
            early_stop_counter = 0
            _remove_old_checkpoints(save_path)
            save_model(save_path, epoch, model, optimizer)
        else:
            early_stop_counter += 1

        epochs.set_description(opt.datasetName)
        epochs.set_postfix({metric_name: f"{validation_score:.4f}"})
        if early_stop_counter >= opt.patience:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best validation {metric_name}={best_validation_score:.4f}"
            )
            break

    writer.close()
    with open(opt.result_txtPath, "a", encoding="utf-8") as result_file:
        result_file.write("======:   ")
        for value in best_run["test"].values():
            result_file.write(f"{value:<15.4f}")
        result_file.write(f"{opt.datasetName:<8}【{opt.note}】{best_run['epoch']}\n")

    return best_global, validation_history, test_history


def configure_dataset(opt):
    defaults = DATASET_DEFAULTS[opt.datasetName]
    opt.dataPath = opt.dataPath or defaults["data_path"]
    if opt.fusion_layer_depth is None:
        opt.fusion_layer_depth = defaults["fusion_layer_depth"]
    return opt


def main():
    opt = configure_dataset(parse_opts())
    device = torch.device(f"cuda:{opt.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs("./log", exist_ok=True)
    logger = TeeLogger("./log/EXTRA.log")
    sys.stdout = logger

    try:
        best_global, validation_history, test_history = train_model(opt, device)
        selected_results = best_result_val(validation_history, test_history)

        with open(opt.result_txtPath, "a", encoding="utf-8") as result_file:
            result_file.write(
                f"########################################## {opt.datasetName}\n"
            )
            result_file.write("Metric:   ")
            for name in selected_results:
                result_file.write(f"{name:<15}")
            result_file.write("\nResult:   ")
            for value in best_global["test"].values():
                result_file.write(f"{value:<15.4f}")
            result_file.write(
                f"{opt.datasetName:<8}【{opt.note}】{best_global['epoch']}\n\n"
            )
        print(best_global["test"])
    finally:
        logger.close()


if __name__ == "__main__":
    main()
