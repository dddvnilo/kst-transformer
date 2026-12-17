"""
KST Transformer - Trening skripta
"""

import argparse
import os

import mlflow
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from kst.model import KSTTransformer, POS_ENCODINGS, INPUT_ENCODERS
from kst.dataset import make_dataloaders, make_loss_mask, make_lenient_loss_mask, make_closure_target
from util.metrics import compute_pos_weight, compute_f1, compute_hamming
from util.paths import ROOT_DIR, DATA_DIR, CHECKPOINT_DIR, resolve_path
from util.config import parse_args_with_config


def parse_args():
    parser = argparse.ArgumentParser(description="Trening skripta")
    parser.add_argument("--data",            type=str,   default="kst_dataset_2-10items_80k_weighted.npz",
                        help="Ime fajla u data/ ili puna putanja")
    parser.add_argument("--epochs",          type=int,   default=200)
    parser.add_argument("--batch-size",      type=int,   default=128)
    parser.add_argument("--lr",              type=float, default=0.000662)
    parser.add_argument("--d-model",         type=int,   default=256)
    parser.add_argument("--nhead",           type=int,   default=8)
    parser.add_argument("--num-layers",      type=int,   default=3)
    parser.add_argument("--dim-feedforward", type=int,   default=256)
    parser.add_argument("--dropout",         type=float, default=0.1)
    parser.add_argument("--pos-encoding",    type=str,   default="none", choices=POS_ENCODINGS,
                        help="Vrsta pozicionog kodiranja. 'none' (default): model je permutaciono "
                             "ekvivarijantan po pitanjima; 'learned': nauceno, kao modeli sa diplomskog")
    parser.add_argument("--input-encoder",   type=str,   default="linear", choices=INPUT_ENCODERS,
                        help="Formiranje tokena pitanja. 'linear' (default): legacy Linear(students, d_model), "
                             "broj studenata fiksiran; 'set': studenti kao skup (proseci i 2x2 tabele "
                             "parova), proizvoljan broj studenata")
    parser.add_argument("--student-count-input", action="store_true", default=False,
                        help="Model uz odgovore dobija i broj studenata (samo uz --input-encoder set)")
    parser.add_argument("--val-ratio",       type=float, default=0.2)
    parser.add_argument("--test-ratio",      type=float, default=0.1)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--checkpoint-dir",  type=str,   default=str(CHECKPOINT_DIR))
    parser.add_argument("--patience",        type=int,   default=200)
    parser.add_argument("--strict-loss",     action="store_true", default=False,
                        help="Izricit strogi rezim: target je Y (Hasse), maska je bazna. "
                             "Podrazumevano ponasanje - zastavica postoji radi simetrije i "
                             "da bi rezim bio izricito zabelezen u MLflow-u.")
    parser.add_argument("--lenient-loss",    action="store_true", default=False,
                        help="Ne kaznjava u loss-u tranzitivno validne, ali nedirektne predikcije")
    parser.add_argument("--closure-loss",    action="store_true", default=False,
                        help="Target je puno tranzitivno zatvorenje Y (model uci ceo skup implikacija)")
    args = parse_args_with_config(parser)
    if sum([args.strict_loss, args.lenient_loss, args.closure_loss]) > 1:
        parser.error("--strict-loss, --lenient-loss i --closure-loss se medjusobno iskljucuju: "
                     "strict trazi Hasse dijagram, lenient izbacuje tranzitivne celije iz loss-a, "
                     "a closure ih trazi kao pozitivne primere.")
    args.data = str(resolve_path(args.data, DATA_DIR))
    return args


def run_epoch(model, loader, optimizer, device, max_items, pos_weight: torch.Tensor, train: bool, lenient: bool = False, closure: bool = False):
    model.train(train)
    total_loss = 0.0
    all_pred, all_target, all_mask = [], [], []

    with torch.set_grad_enabled(train):
        for X, Y, item_counts in loader:
            X, Y, item_counts = X.to(device), Y.to(device), item_counts.to(device)

            pred = model(X, item_counts)

            # closure rezim: target je puno tranzitivno zatvorenje umesto Hasse dijagrama;
            # maska ostaje standardna, tj. tranzitivne celije se traze kao pozitivni primeri
            target = make_closure_target(Y) if closure else Y

            mask = make_loss_mask(item_counts, max_items)
            if lenient:
                mask = make_lenient_loss_mask(Y, mask)

            # BCE loss nad pojedinacnim relacijama
            # zbog neizbalansiranosti 0 i 1 u matricama na output-u koristi se pos_weight -> kada model predivdi 0 a trebalo je 1 kaznjava se pos_weight puta
            loss = F.binary_cross_entropy_with_logits(pred[mask], target[mask], pos_weight=pos_weight)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            all_pred.append(pred.detach())
            # metrike se racunaju nad istim targetom nad kojim se racuna i loss
            all_target.append(target)
            all_mask.append(mask)

    avg_loss = total_loss / len(loader)
    all_pred_cat   = torch.cat(all_pred)
    all_target_cat = torch.cat(all_target)
    all_mask_cat   = torch.cat(all_mask)
    f1      = compute_f1(all_pred_cat, all_target_cat, all_mask_cat)
    hamming = compute_hamming(all_pred_cat, all_target_cat, all_mask_cat)
    return avg_loss, f1, hamming


def plot_training_curves(train_losses, val_losses, train_f1s, val_f1s, train_hammings, val_hammings, save_path):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4))

    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, label="Train")
    ax1.plot(epochs, val_losses,   label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoha")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_f1s, label="Train")
    ax2.plot(epochs, val_f1s,   label="Val")
    ax2.set_title("F1 Score")
    ax2.set_xlabel("Epoha")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True)

    ax3.plot(epochs, train_hammings, label="Train")
    ax3.plot(epochs, val_hammings,   label="Val")
    ax3.set_title("Hamming Loss")
    ax3.set_xlabel("Epoha")
    ax3.set_ylim(0, 1)
    ax3.legend()
    ax3.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # NOTE: Novije verzije MLflow-a stavljaju cist file-store (./mlruns metapodaci) u
    # "maintenance mode" - koristimo SQLite backend za metapodatke (params/metrics),
    # artifact-i (checkpoint, krive) i dalje idu u lokalni ./mlruns folder.
    mlflow.set_tracking_uri(f"sqlite:///{ROOT_DIR / 'mlflow.db'}")

    with mlflow.start_run():
        mlflow.log_params(vars(args))

        train_loader, val_loader, test_loader = make_dataloaders(
            args.data,
            batch_size=args.batch_size,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

        # Citamo max_items i students iz prvog batcha da ne moramo da ih prosledjujemo rucno
        X_sample, _, _ = next(iter(train_loader))
        _, students, max_items = X_sample.shape

        model = KSTTransformer(
            max_items=max_items,
            students=students,
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            pos_encoding=args.pos_encoding,
            input_encoder=args.input_encoder,
            student_count_input=args.student_count_input,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        pw = compute_pos_weight(train_loader, max_items, lenient=args.lenient_loss, closure=args.closure_loss)
        pos_weight = torch.tensor([pw], device=device)
        regime = "closure" if args.closure_loss else ("lenient" if args.lenient_loss else "strict")
        print(f"Rezim treninga: {regime}")
        print(f"pos_weight: {pw:.2f}  (nula/jedinica odnos u trening setu)")

        os.makedirs(args.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(args.checkpoint_dir, "best.pt")
        best_val_loss = float("inf")
        epochs_without_improvement = 0

        train_losses, val_losses     = [], []
        train_f1s,    val_f1s        = [], []
        train_hammings, val_hammings = [], []

        for epoch in range(1, args.epochs + 1):
            train_loss, train_f1, train_hamming = run_epoch(model, train_loader, optimizer, device, max_items, pos_weight, train=True, lenient=args.lenient_loss, closure=args.closure_loss)
            val_loss,   val_f1,   val_hamming   = run_epoch(model, val_loader,   optimizer, device, max_items, pos_weight, train=False, lenient=args.lenient_loss, closure=args.closure_loss)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_f1s.append(train_f1)
            val_f1s.append(val_f1)
            train_hammings.append(train_hamming)
            val_hammings.append(val_hamming)

            print(
                f"Epoch {epoch:>3}/{args.epochs} | "
                f"Train loss: {train_loss:.4f} | Train F1: {train_f1:.3f} | Train Hamming: {train_hamming:.3f} | "
                f"Val loss: {val_loss:.4f} | Val F1: {val_f1:.3f} | Val Hamming: {val_hamming:.3f}"
            )

            mlflow.log_metrics({
                "train_loss":    train_loss,
                "val_loss":      val_loss,
                "train_f1":      train_f1,
                "val_f1":        val_f1,
                "train_hamming": train_hamming,
                "val_hamming":   val_hamming,
            }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save({
                    "epoch":           epoch,
                    "model_state":     model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_loss":        val_loss,
                    "val_f1":          val_f1,
                    "args":            vars(args),
                }, checkpoint_path)
                print(f"  -> Checkpoint sacuvan (val_loss={val_loss:.4f})")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"\nEarly stopping - val loss se nije poboljsao {args.patience} epoha zaredom.")
                    break

        # Plotovi
        curves_path = os.path.join(args.checkpoint_dir, "training_curves.png")
        plot_training_curves(train_losses, val_losses, train_f1s, val_f1s, train_hammings, val_hammings, curves_path)
        print(f"\nKrive sacuvane: {curves_path}")

        # Test evaluacija sa najboljim modelom
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        test_loss, test_f1, test_hamming = run_epoch(model, test_loader, optimizer, device, max_items, pos_weight, train=False, lenient=args.lenient_loss, closure=args.closure_loss)
        print(f"Test | Loss: {test_loss:.4f} | F1: {test_f1:.3f} | Hamming: {test_hamming:.3f}")

        mlflow.log_metrics({
            "test_loss":    test_loss,
            "test_f1":      test_f1,
            "test_hamming": test_hamming,
        })

        mlflow.log_artifact(checkpoint_path)
        mlflow.log_artifact(curves_path)



if __name__ == "__main__":
    main()
