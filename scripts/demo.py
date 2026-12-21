import argparse
import os
import numpy as np
import torch

from learning_spaces.kst import simu, hasse
from kst.model import KSTTransformer
from util.generate_dataset_util import transitive_closure

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR    = os.path.join(_SCRIPTS_DIR, "..")


def parse_args():
    parser = argparse.ArgumentParser(description="KST Transformer demo")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_ROOT_DIR, "checkpoints", "10items_closure_set_encoder", "best_10items_80k_weighted_200epochs_closure_set_encoder.pt"))
    parser.add_argument("--students",   type=int,   default=500,
                        help="Broj simuliranih studenata - samo za 'set' model; legacy 'linear' model "
                             "ima broj studenata fiksiran arhitekturom")
    parser.add_argument("--ce",         type=float, default=0.01,  help="Careless error stopa")
    parser.add_argument("--lg",         type=float, default=0.05, help="Lucky guess stopa")
    parser.add_argument("--threshold",  type=float, default=0.5,  help="Threshold za sigmoid")
    return parser.parse_args()

# TRUE_IMP = [
#     (1, 2),   # c ne moze bez b
#     (0, 4),   # e ne moze bez a
#     (2, 4),   # e ne moze bez c
#     (3, 4),   # e ne moze bez d
# ]
# N_ITEMS = 5

TRUE_IMP = [
    # zajednicko stablo 0 -> 1 -> ... -> 7
    (0,1),
    (1,2),
    (2,3),
    (3,4),
    (4,5),
    (5,6),
    (6,7),
    # grana 1: 7 -> 8 -> 9 -> 10
    (7,8),
    (8,9),
    (9,10),
    # grana 2: 7 -> 11 -> 12 -> 13 -> 14
    (7,11),
    (11,12),
    (12,13),
    (13,14),
]
N_ITEMS = 15


def load_model(checkpoint_path: str, device, students: int):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_args = checkpoint.get("args", {})
    state      = checkpoint["model_state"]

    # checkpointi sa diplomskog nemaju ove kljuceve - svi su imali nauceno poziciono kodiranje
    # i legacy linear ulazni enkoder
    pos_encoding  = saved_args.get("pos_encoding", "learned")
    input_encoder = saved_args.get("input_encoder", "linear")

    # Ucitavamo dimenzije sa broj studenata i broj pitanja da bi simulirali unos bez hardkodovanih vrednosti.
    # Broj studenata je deo arhitekture samo kod legacy linear enkodera; "set" model prima
    # proizvoljan broj studenata, pa se koristi prosledjeni.
    # max_items je deo arhitekture samo uz nauceno poziciono kodiranje; bez njega model prima
    # proizvoljan broj pitanja, pa ulaz ne treba paddovati.
    if input_encoder == "linear":
        students = state["input_projection.weight"].shape[1]
    max_items = state["positional_encoding.weight"].shape[0] if pos_encoding == "learned" else N_ITEMS

    model = KSTTransformer(
        max_items=max_items,
        students=students,
        d_model=saved_args.get("d_model"),
        nhead=saved_args.get("nhead"),
        num_encoder_layers=saved_args.get("num_layers"),
        dim_feedforward=saved_args.get("dim_feedforward"),
        dropout=0.0,
        pos_encoding=pos_encoding,
        input_encoder=input_encoder,
        student_count_input=saved_args.get("student_count_input", False),
    ).to(device)
    model.load_state_dict(state)
    model.eval()

    return model, students, max_items, checkpoint


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, students, max_items, checkpoint = load_model(args.checkpoint, device, args.students)

    assert N_ITEMS <= max_items, (
        f"N_ITEMS={N_ITEMS} je vece od max_items={max_items} na kojima je model treniran."
    )

    print(f"{'='*55}")
    print(f"  KST Transformer Demo")
    print(f"{'='*55}")
    print(f"  Checkpoint: epoha {checkpoint.get('epoch','?')} | "
          f"val_loss={checkpoint.get('val_loss',0):.4f} | "
          f"val_F1={checkpoint.get('val_f1',0):.3f}")
    print(f"  students={students}, max_items={max_items}, N_ITEMS={N_ITEMS}")
    print(f"{'='*55}\n")

    print(f"Prave implikacije: {sorted(TRUE_IMP)}")
    print(f"Simuliram odgovore ({students} studenata, {N_ITEMS} pitanja)...\n")

    # Simulacija odgovora studenata - simu ocekuje kvazi-poredak (tranzitivno zatvorenu relaciju),
    # kao i u generatoru dataseta
    sim = simu(
        items=N_ITEMS,
        size=students,
        ce=args.ce,
        lg=args.lg,
        delta=0.5,
        imp=transitive_closure(TRUE_IMP, N_ITEMS),
    )

    # Odgovori studenata iz simulacije
    student_responses = np.array(sim["dataset"], dtype=np.float32)  # (students, N_ITEMS)

    # Priprema ulaza - tenzor odgovora studenata sa paddovanim nulama za pitanja koja ne postoje
    X_padded = np.zeros((students, max_items), dtype=np.float32)
    X_padded[:, :N_ITEMS] = student_responses

    X_tensor   = torch.from_numpy(X_padded).unsqueeze(0).to(device)  # (1, students, max_items)
    item_count = torch.tensor([N_ITEMS], dtype=torch.long, device=device)

    # Predikcija modela
    with torch.no_grad():
        logits = model(X_tensor, item_count)   # (1, max_items, max_items)

    # Logits u verovatnoce
    probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()  # (max_items, max_items)

    # Adjacency matrica relacija izmedju pitanja sa vrednostima True i False
    adj = (probs[:N_ITEMS, :N_ITEMS] > args.threshold).astype(np.float32)
    np.fill_diagonal(adj, 0)

    # Implikacije iz adjacency matrice
    pred_imp = {(i, j) for i in range(N_ITEMS) for j in range(N_ITEMS) if adj[i, j] > 0}
    # Model treniran na zatvorenju predvidja i tranzitivne veze, pa se sa zatvorenjem i poredi;
    # stariji modeli (strict, lenient) predvidjaju Hasse dijagram
    closure = checkpoint.get("args", {}).get("closure_loss", False)
    true_set = set(transitive_closure(TRUE_IMP, N_ITEMS) if closure else TRUE_IMP)

    # Prikaz verovatnoca
    print("Matrica verovatnoca (i -> j znaci j zahteva i kao prerequisit):")
    header = "      " + "  ".join(f"  {j}" for j in range(N_ITEMS))
    print(header)
    for i in range(N_ITEMS):
        row = f"  {i}  |"
        for j in range(N_ITEMS):
            row += f" {probs[i,j]:.2f}"
        print(row)

    # Rezultati
    total_cells = N_ITEMS * (N_ITEMS - 1)  # bez dijagonale
    wrong = len(pred_imp.symmetric_difference(true_set))
    hamming = wrong / total_cells if total_cells > 0 else 0.0

    tp = pred_imp & true_set
    fp = pred_imp - true_set
    fn = true_set - pred_imp

    print(f"\n{'='*55}")
    print(f"  Prave implikacije:         {sorted(true_set)}")
    print(f"  Predvidjene:               {sorted(pred_imp)}")
    print(f"  Tacno predvidjene (TP):    {sorted(tp)}")
    print(f"  Pogresno predvidjene (FP): {sorted(fp)}")
    print(f"  Promasene (FN):            {sorted(fn)}")
    print(f"{'='*55}")
    print(f"  Hamming loss: {hamming:.3f}  ({wrong}/{total_cells} pogresnih predikcija)")
    print(f"{'='*55}\n")

    # Hasse dijagram
    if pred_imp:
        print("Hasse dijagram predvidjenih implikacija:")
        try:
            hasse_out = hasse(pred_imp, N_ITEMS)
            print(hasse_out)
        except PermissionError:
            pass  # Windows bug: hasse() ne moze da obrize temp fajl pre stampanja
    else:
        print("Model nije predvideo nijednu implikaciju.")


if __name__ == "__main__":
    main()
