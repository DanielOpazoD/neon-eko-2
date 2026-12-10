"""Compare both filters at each requested persistence on identical acquired frames."""
import sys
from pathlib import Path
from statistics import median

from auditColorJet import acquisitions, timing_events, write_csv


def compare_trials(root, output):
    events, summary = [], []
    for name in ("0", "0.01", "0.35", "0.7"):
        before = acquisitions(root / ("tiempos-" + name))
        after = acquisitions(root / ("final-" + name))
        assert before.keys() <= after.keys() and before
        for key, a in before.items():
            b = after[key]
            for field in ("id", "anatomy", "valve", "settings", "color", "probes", "sweep"):
                assert a[field] == b[field], (key,field)
            assert len(a["frames"]) == len(b["frames"])
            for x,y in zip(a["frames"],b["frames"]):
                for field in ("time","phase","frame","station","geometry","localSpeed","q"):
                    assert x[field] == y[field], (key,field)
            for version, study in (("antes",a),("despues",b)):
                study_events = timing_events(study)
                for row in study_events:
                    events.append(dict(version=version,**row))
                for event in ("start","stop"):
                    for station in range(4):
                        sample = [v for v in study_events if v["event"] == event and v["station"] == station]
                        timed = [v["first_changed_ms"] for v in sample if not v["censored"]]
                        summary.append(dict(version=version,case=study["id"],anatomy=study["anatomy"],
                                            valve=study["valve"],station=station,persistence=name,event=event,
                                            events=len(sample),observed=len(timed),min_ms=min(timed,default=None),
                                            median_ms=median(timed) if timed else None,max_ms=max(timed,default=None)))
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"transiciones.csv",events)
    write_csv(output/"tiempos.csv",summary)
    return events


if __name__=="__main__":
    print(len(compare_trials(Path(sys.argv[1]),Path(sys.argv[2]))), "transiciones de adquisición")
