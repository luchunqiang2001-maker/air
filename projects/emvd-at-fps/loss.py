def charb(x):
    return (x.square() + 1e-6).sqrt().mean()


def haar_error(d):
    a, b = d[..., ::2, ::2], d[..., ::2, 1::2]
    c, e = d[..., 1::2, ::2], d[..., 1::2, 1::2]
    bands = (a+b+c+e, a-b+c-e, a+b-c-e, a-b-c+e)
    return sum(w * charb(x / 2) for w, x in zip((0.5, 1., 1., 1.), bands))


def objective(model, pred, gt, cfg):
    d = pred - gt
    parts = {"rec": d.abs().mean() if cfg.exp == "E0" else charb(d),
             "inv": model.inverse_loss()}
    if cfg.exp in ("E2", "E3"):
        parts["dwt"] = cfg.dwt * haar_error(d)
    if cfg.exp == "E3":
        parts["temp"] = cfg.temp * charb(d[:, 1:] - d[:, :-1])
    return sum(parts.values()), parts
