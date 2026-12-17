"""Plumbing check for cert_pipeline_v2 on synthetic CERT-schema data. Says nothing about real results."""
import tempfile
import cert_pipeline as cp, cert_pipeline_v2 as v2
from test_cert_pipeline import make_fake_cert

def main():
    with tempfile.TemporaryDirectory() as root:
        data, ans, users = make_fake_cert(root, n_users=60, n_insiders=14, days=160)
        ins = cp.load_insiders(ans)
        feats = cp.build_hourly_features(data, users)
        res, metrics = v2.run_experiment(feats, ins)
        print(metrics.round(3).to_string())
        assert res["s"].between(0, 100).all() and res["p"].notna().all()
        assert metrics.loc["day_AUC", "Adaptive engine"] > 0.5
        # lockout must not be permanent: some user has events after a lockout that are not lockout
        r = res.sort_values(["user", "day"])
        after = r.groupby("user")["a_dec"].apply(lambda s: (s.shift(1) == "lockout") & (s != "lockout")).any()
        print("re-entry after lockout observed:", bool(after))
        print("\nV2 PIPELINE OK (synthetic plumbing check only)")

if __name__ == "__main__":
    main()
