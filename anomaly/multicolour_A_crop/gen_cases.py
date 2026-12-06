"""Write cases.json for a round. python gen_cases.py r1|r2|... ; a copy is kept as cases_<round>.json."""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); COL = ["blue", "red", "beige", "green"]


def grid(variants, folds, maps_fold=0):
    out = []
    for name, kw in variants.items():
        for c in COL:
            for f in folds:
                out.append(dict(name="%s_%s_f%d" % (name, c, f), colours=[c], fold=f, save_maps=(f == maps_fold), **kw))
    return out


R = {
 # localisation and crop mode; wide_resnet50_2, 256 px, 480 video
 "r1": grid({"v1mask": dict(loc="v1"), "v2mask": {}, "v2keep": dict(mode="keep"), "v2rot": dict(mode="maskrot"), "v2maskdrop": dict(drop_cut=True)}, [0, 1]),
 # final localiser (finer colour bins, walls of beige inside the outline). Mask dilation, padding, keep
 "r2a": grid({"base": {}, "dil00": dict(dilate=0.0), "dil05": dict(dilate=0.05), "dil20": dict(dilate=0.20), "pad105": dict(pad=1.05), "pad140": dict(pad=1.40), "keep": dict(mode="keep")}, [0, 1]),
 # resolution: crop size, source video; frame sub-sampling for training
 "r2b": grid({"s384": dict(size=384), "hd256": dict(res="1080"), "hd384": dict(res="1080", size=384), "hd448": dict(res="1080", size=448), "ts3": dict(train_step=3), "ts12": dict(train_step=12)}, [0, 1]),
}
if __name__ == "__main__":
    cs = R[sys.argv[1]]; json.dump({"cases": cs}, open(os.path.join(HERE, "cases.json"), "w"), indent=0); json.dump({"cases": cs}, open(os.path.join(HERE, "cases_%s.json" % sys.argv[1]), "w"), indent=0); print(len(cs), "cases")
