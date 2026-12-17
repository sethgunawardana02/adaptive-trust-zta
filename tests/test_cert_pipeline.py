"""
End-to-end check of cert_pipeline.py on a small SYNTHETIC dataset written in the real
CERT r4.2 file schema (logon/device/file/email/http .csv + insiders.csv).
This validates the plumbing only. It says nothing about real-data performance.
Run: python test_cert_pipeline.py
"""
import os, tempfile
import numpy as np, pandas as pd
import cert_pipeline as cp

F = "%m/%d/%Y %H:%M:%S"


def make_fake_cert(root, n_users=30, n_insiders=4, days=120, seed=1):
    rng = np.random.default_rng(seed)
    data, ans = os.path.join(root, "r4.2"), os.path.join(root, "answers")
    os.makedirs(data); os.makedirs(ans)
    users = [f"USR{i:04d}" for i in range(n_users)]
    insiders = users[:n_insiders]
    start0 = pd.Timestamp("2010-01-04")
    L, D, Fi, E, H, ins = [], [], [], [], [], []
    for u in users:
        pc = f"PC-{u[-4:]}"
        att_start = start0 + pd.Timedelta(days=int(days * 0.7))
        att_end = att_start + pd.Timedelta(days=10)
        if u in insiders:
            ins.append(dict(dataset="4.2", scenario=1, details="x.csv", user=u,
                            start=att_start.strftime(F), end=att_end.strftime(F)))
        for d in range(days):
            day = start0 + pd.Timedelta(days=d)
            if day.dayofweek >= 5:
                continue
            on = day + pd.Timedelta(hours=8, minutes=int(rng.integers(0, 40)))
            L.append((f"L{len(L)}", on.strftime(F), u, pc, "Logon"))
            L.append((f"L{len(L)}", (on + pd.Timedelta(hours=9)).strftime(F), u, pc, "Logoff"))
            for _ in range(rng.integers(3, 9)):
                t = day + pd.Timedelta(hours=int(rng.integers(8, 18)), minutes=int(rng.integers(0, 60)))
                H.append((f"H{len(H)}", t.strftime(F), u, pc, "http://news.example.com/a", "x"))
                if rng.random() < 0.4:
                    Fi.append((f"F{len(Fi)}", t.strftime(F), u, pc, "a.doc", "x"))
                if rng.random() < 0.3:
                    E.append((f"E{len(E)}", t.strftime(F), u, pc, f"b@{cp.COMPANY_EMAIL_DOMAIN}", "", "", u, 100, 0, "x"))
            if u in insiders and att_start <= day <= att_end:
                for _ in range(3):
                    t = day + pd.Timedelta(hours=int(rng.integers(20, 23)), minutes=int(rng.integers(0, 60)))
                    L.append((f"L{len(L)}", t.strftime(F), u, "PC-OTHER", "Logon"))
                    D.append((f"D{len(D)}", t.strftime(F), u, "PC-OTHER", "Connect"))
                    H.append((f"H{len(H)}", t.strftime(F), u, "PC-OTHER", "http://wikileaks.org/x", "x"))
                    for _ in range(8):
                        Fi.append((f"F{len(Fi)}", t.strftime(F), u, "PC-OTHER", "s.doc", "x"))
                    E.append((f"E{len(E)}", t.strftime(F), u, "PC-OTHER", "me@gmail.com", "", "", u, 900, 2, "x"))
    pd.DataFrame(L, columns="id,date,user,pc,activity".split(",")).to_csv(f"{data}/logon.csv", index=False)
    pd.DataFrame(D, columns="id,date,user,pc,activity".split(",")).to_csv(f"{data}/device.csv", index=False)
    pd.DataFrame(Fi, columns="id,date,user,pc,filename,content".split(",")).to_csv(f"{data}/file.csv", index=False)
    pd.DataFrame(E, columns="id,date,user,pc,to,cc,bcc,from,size,attachments,content".split(",")).to_csv(f"{data}/email.csv", index=False)
    pd.DataFrame(H, columns="id,date,user,pc,url,content".split(",")).to_csv(f"{data}/http.csv", index=False)
    pd.DataFrame(ins).to_csv(f"{ans}/insiders.csv", index=False)
    return data, ans, users


def main():
    with tempfile.TemporaryDirectory() as root:
        data, ans, users = make_fake_cert(root)
        insiders = cp.load_insiders(ans)
        assert len(insiders) == 4 and insiders["start"].notna().all()
        feats = cp.build_hourly_features(data, users)
        assert {"n_device", "n_http_risky", "n_other_pc", "n_email_ext"} <= set(feats.columns)
        sig = cp.attach_labels(cp.compute_signal(feats), insiders)
        assert sig["s"].between(0, 100).all()
        assert sig.loc[sig.malicious == 1, "s"].mean() < sig.loc[sig.malicious == 0, "s"].mean(), \
            "attack hours should score lower than normal hours"
        res = cp.run_engines(sig)
        metrics = cp.evaluate(res)
        print(metrics.round(3).to_string())
        assert metrics.loc["insiders_caught", "Adaptive engine"].split("/")[0] != "0"
        print("\nPIPELINE OK (synthetic plumbing check only)")


if __name__ == "__main__":
    main()
