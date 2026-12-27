from pathlib import Path

from opts import parse_opts

DATASET_DEFAULTS = {
    "mosi": {
        "data_path": "./datasets/mosi_unaligned_50_reason.pkl",
        "fusion_layer_depth": 3,
    },
    "mosei": {
        "data_path": "./datasets/mosei_unaligned_50_reason.pkl",
        "fusion_layer_depth": 2,
    }
}


def evaluate(opt):
    import torch

    from core.dataset import MMDataset
    from core.metric import MetricsTop
    from core.utils import AverageMeter, setup_seed
    from model.EXTRA import EXTRA

    defaults = DATASET_DEFAULTS[opt.datasetName]
    opt.dataPath = opt.dataPath or defaults["data_path"]
    if not opt.test_checkpoint:
        directory = (
            Path(opt.models_save_root)
            / f"{opt.project_name}_seed{opt.seed}"
            / opt.datasetName
        )
        candidates = sorted(directory.glob("epoch_*.pth"))
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one checkpoint in {directory}, found {len(candidates)}. "
                "Specify a file with --test_checkpoint."
            )
        opt.test_checkpoint = candidates[0]
    opt.fusion_layer_depth = (
        opt.fusion_layer_depth
        if opt.fusion_layer_depth is not None
        else defaults["fusion_layer_depth"]
    )
    opt.use_bert = True
    opt.need_truncated = True
    opt.need_data_aligned = True
    opt.seq_lens = [50, 50, 50]

    device = torch.device(f"cuda:{opt.device}" if torch.cuda.is_available() else "cpu")
    if opt.seed is not None:
        setup_seed(opt.seed)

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

    checkpoint = torch.load(opt.test_checkpoint, map_location=device, weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict)

    dataset = MMDataset(opt, mode="test")
    loss_fn = torch.nn.MSELoss()
    metrics = MetricsTop().getMetics(opt.datasetName)
    losses = AverageMeter()
    y_pred, y_true = [], []

    model.eval()
    with torch.no_grad():
        for sample in dataset:
            model_inputs = {
                "text": sample["text"].unsqueeze(0).to(device),
                "audio": sample["audio"].unsqueeze(0).to(device),
                "visual": sample["vision"].unsqueeze(0).to(device),
                "audio_clue": sample["audio_clue_bert"].unsqueeze(0).to(device),
                "visual_clue": sample["visual_clue_bert"].unsqueeze(0).to(device),
                "text_clue": sample["text_clue_bert"].unsqueeze(0).to(device),
            }
            label = sample["labels"]["M"].view(-1, 1).to(device)
            output = model(**model_inputs)
            losses.update(loss_fn(output, label).item(), label.size(0))
            y_pred.append(output.cpu())
            y_true.append(label.cpu())

    results = metrics(torch.cat(y_pred), torch.cat(y_true))
    print(f"dataset: {opt.datasetName}")
    print(f"checkpoint: {opt.test_checkpoint}")
    print(f"loss: {losses.value_avg:.4f}")
    for name, value in results.items():
        print(f"{name}: {value:.4f}")
    return results


if __name__ == "__main__":
    evaluate(parse_opts())
