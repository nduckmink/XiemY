"""Gradio page for the demo: wardrobe photos -> taste swipes -> outfit per occasion.

Run from the Colab notebook (notebooks/12-demo-real-wardrobe-colab.ipynb), which builds the
Stylist (FashionCLIP, compatibility model, occasion models) and calls build_app(...).launch().
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xiemy.demo.stylist import GROUP_VI, Stylist, outfit_strip
from xiemy.experiments.exp008 import NEEDS, OCCASIONS
from xiemy.outfit.feedback import Swipe, append_swipes

OCC_LABEL = {o.label: o.key for o in OCCASIONS}
NEED_LABEL = {"(không chọn)": "", **{n.label: n.key for n in NEEDS}}
VI_GROUP = {v: k for k, v in GROUP_VI.items()}

HELP = """**Cách chụp ảnh:** mỗi ảnh một món, trải phẳng hoặc treo móc, chụp thẳng, đủ sáng. Nền
không cần trơn: máy sẽ tách nền. Cần ít nhất vài áo, vài quần và 1 đến 2 đôi giày; áo khoác nếu
có."""


def build_app(stylist: Stylist, cards: list[list[str]], card_emb: list[np.ndarray]):
    import gradio as gr

    def read_photos(files, remove_bg):
        if not files:
            return gr.update(), gr.update(), "Chưa chọn ảnh nào."
        paths = [f if isinstance(f, str) else f.name for f in files]
        stylist.add_photos(paths, remove_bg=bool(remove_bg))
        return _wardrobe_views()

    def _wardrobe_views():
        t = stylist.wardrobe.table()
        gallery = [(p, f"{GROUP_VI.get(g, g)} · {c}") for p, g, c in
                   zip(stylist.wardrobe.paths, t["group"], t["category"])]
        t = t.assign(group=t["group"].map(lambda g: GROUP_VI.get(g, g)))
        counts = t["group"].value_counts().to_dict()
        msg = f"Tủ đồ có {len(t)} món: " + ", ".join(f"{v} {k}" for k, v in counts.items())
        if "category_original" in t:
            diff = int((t["category_original"] != t["category"]).sum())
            msg += (f". Tách nền đổi kết quả nhận loại ở {diff} món (cột category_original là "
                    "kết quả trên ảnh gốc).")
        return gallery, t, msg

    def save_groups(table):
        groups = [VI_GROUP.get(str(g).strip(), str(g).strip()) for g in table["group"]]
        stylist.set_groups(groups)
        return _wardrobe_views()

    # -- taste swipes -------------------------------------------------------------------------
    def show_card(i):
        if i >= len(cards):
            return None, f"Xong {len(cards)} bộ. Sang bước 3 để xem gợi ý."
        return outfit_strip(cards[i]), f"Bộ {i + 1} / {len(cards)}: anh có thích bộ này không?"

    def taste_swipe(i, liked_idx, disliked_idx, liked: bool):
        if i < len(cards):
            (liked_idx if liked else disliked_idx).append(i)
            append_swipes(stylist.swipe_file, [Swipe(stylist.user, "taste",
                                                     [Path(p).name for p in cards[i]], liked)])
            i += 1
        lk = np.concatenate([card_emb[j] for j in liked_idx]) if liked_idx else np.zeros((0, 1))
        dk = (np.concatenate([card_emb[j] for j in disliked_idx]) if disliked_idx
              else np.zeros((0, 1)))
        if len(lk):
            stylist.set_taste(lk, dk)
        img, msg = show_card(i)
        return i, liked_idx, disliked_idx, img, msg

    # -- suggestions --------------------------------------------------------------------------
    def suggest(occ_label, need_label):
        res = stylist.suggest(OCC_LABEL[occ_label], NEED_LABEL.get(need_label) or None)
        imgs = [outfit_strip(o) for o in res["outfits"]] + [None] * (3 - len(res["outfits"]))
        lines = []
        if not res["outfits"]:
            lines.append("**Tủ đồ chưa có bộ nào hợp dịp này.**")
        if res["hint"]:
            lines.append(f"**Còn thiếu:** {res['hint']}")
        lines.append(f"Điểm hợp dịp: khởi đầu từ {res.get('prior', '')}; "
                     f"đã học từ {res['n_swipes']} lượt quẹt của anh cho dịp này.")
        return (*imgs, "\n\n".join(lines), res["outfits"])

    def outfit_swipe(k, liked, occ_label, need_label, outfits):
        if outfits and k < len(outfits):
            stylist.swipe(OCC_LABEL[occ_label], outfits[k], liked, NEED_LABEL.get(need_label, ""))
        return suggest(occ_label, need_label)

    with gr.Blocks(title="XiemY demo") as app:
        gr.Markdown("# XiemY: gợi ý đồ từ tủ đồ của anh")
        with gr.Tab("1. Tủ đồ"):
            gr.Markdown(HELP)
            files = gr.File(file_count="multiple", file_types=["image"], label="Ảnh từng món")
            nobg = gr.Checkbox(value=True, label="Tách nền trước khi nhận diện (bỏ chọn để so "
                               "với ảnh gốc)")
            read = gr.Button("Đọc ảnh", variant="primary")
            msg = gr.Markdown()
            gallery = gr.Gallery(label="Máy nhận ra", columns=4, height="auto")
            gr.Markdown("Sửa cột **group** nếu máy nhận sai (áo, quần, giày, áo khoác, bỏ qua), "
                        "rồi bấm Lưu.")
            table = gr.Dataframe(interactive=True, wrap=True)
            save = gr.Button("Lưu sửa")
            read.click(read_photos, [files, nobg], [gallery, table, msg])
            save.click(save_groups, table, [gallery, table, msg])
            app.load(_wardrobe_views, None, [gallery, table, msg])
        with gr.Tab("2. Gu của anh"):
            i_state, lk_state, dk_state = gr.State(0), gr.State([]), gr.State([])
            card = gr.Image(label="Bộ mẫu", interactive=False)
            card_msg = gr.Markdown()
            with gr.Row():
                no = gr.Button("👎 Không thích")
                yes = gr.Button("👍 Thích", variant="primary")
            outs = [i_state, lk_state, dk_state, card, card_msg]
            yes.click(lambda i, a, b: taste_swipe(i, a, b, True), [i_state, lk_state, dk_state],
                      outs)
            no.click(lambda i, a, b: taste_swipe(i, a, b, False), [i_state, lk_state, dk_state],
                     outs)
            app.load(lambda: show_card(0), None, [card, card_msg])
        with gr.Tab("3. Gợi ý"):
            with gr.Row():
                occ = gr.Dropdown(list(OCC_LABEL), value=OCCASIONS[0].label, label="Dịp")
                need = gr.Dropdown(list(NEED_LABEL), value="(không chọn)", label="Nhu cầu")
            go = gr.Button("Gợi ý", variant="primary")
            outfits_state = gr.State([])
            imgs, rows = [], []
            for k in range(3):
                imgs.append(gr.Image(label=f"Bộ {k + 1}", interactive=False))
                with gr.Row():
                    rows.append((gr.Button(f"👎 Bộ {k + 1}"), gr.Button(f"👍 Bộ {k + 1}")))
            note = gr.Markdown()
            sug_out = [*imgs, note, outfits_state]
            go.click(suggest, [occ, need], sug_out)
            for k, (b_no, b_yes) in enumerate(rows):
                b_yes.click(lambda o, n, s, k=k: outfit_swipe(k, True, o, n, s),
                            [occ, need, outfits_state], sug_out)
                b_no.click(lambda o, n, s, k=k: outfit_swipe(k, False, o, n, s),
                           [occ, need, outfits_state], sug_out)
    return app
