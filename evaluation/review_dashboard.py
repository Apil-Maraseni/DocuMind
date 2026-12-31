"""Run from DocuMind root: python -m streamlit run evaluation/review_dashboard.py --server.address 127.0.0.1"""
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.evaluate_answer_quality import (
    DEFAULT, GRADES, LOCAL, DIMENSIONS, FLAGS, index, read, summarize, validate
)

DEST = LOCAL / "human_grades.json"
LABELS = dict(correctness="Correctness", completeness="Completeness",
              faithfulness="Faithfulness", citation_correctness="Citation correctness",
              unsupported_claim="Contains an unsupported claim",
              unnecessary_refusal="Unnecessary refusal")


def commit(sheet, expected, answers):
    """Atomic single-user save. Reject stale snapshots from another tab."""
    validate(answers, index(sheet["grades"]))
    DEST.parent.mkdir(parents=True, exist_ok=True)
    lock = DEST.with_suffix(".lock")
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    temp = None
    try:
        if (DEST.read_bytes() if DEST.exists() else None) != expected:
            raise ValueError("Reviews changed in another tab. Reload before saving.")
        validate(index(read(DEFAULT)["details"]), index(sheet["grades"]))
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=DEST.parent,
                                         delete=False) as f:
            temp = Path(f.name)
            json.dump(sheet, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, DEST)
    finally:
        if temp:
            temp.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def main():
    st.set_page_config(page_title="DocuMind | Answer review", layout="wide")
    try:
        answers = index(read(DEFAULT)["details"])
        baseline = read(GRADES)
        initial = index(baseline["grades"])
        validate(answers, initial)
        raw = DEST.read_bytes() if DEST.exists() else None
        sheet = json.loads(raw) if raw is not None else read(GRADES)
        grades = index(sheet["grades"])
        validate(answers, grades)
    except (ValueError, KeyError, OSError, TypeError) as err:
        st.error(f"Cannot open matching answers and grades. {err}")
        st.code(str(DEFAULT))
        st.code(str(GRADES))
        st.stop()

    state = st.session_state
    ids = sorted(answers)
    reviewed = [g for g in grades.values() if g["human_reviewed"]]
    pending = [k for k in ids if not grades[k]["human_reviewed"]]
    flagged = [k for k in ids if any(initial[k][d]<1 for d in DIMENSIONS)
               or any(grades[k][d]<1 for d in DIMENSIONS) or any(grades[k][f] for f in FLAGS)]
    if "jump" in state:
        state["current"] = state.pop("jump")
    state.setdefault("current",pending[0] if pending else ids[0])
    with st.sidebar:
        st.title("DocuMind")
        st.caption("HUMAN REVIEW  /  SAMPLE.PDF")
        st.progress(len(reviewed)/len(ids))
        st.write(f"**{len(reviewed)} of {len(ids)}** reviewed")
        st.caption("Save edits before switching questions. Drafts remain pending.")
        key = st.selectbox("Question",ids,key="current",
            format_func=lambda k: k + (" · reviewed" if k not in pending else " · pending"))
        pos = ids.index(key)
        left,right = st.columns(2)
        if left.button("Previous",disabled=pos==0):
            state.jump=ids[pos-1]
            st.rerun()
        if right.button("Next",disabled=pos==len(ids)-1):
            state.jump=ids[pos+1]
            st.rerun()
        if st.button("Next pending",disabled=not pending):
            state.jump=next(i for i in ids[pos+1:]+ids[:pos+1] if i in pending)
            st.rerun()
        with st.expander(f"Review flags ({len(flagged)})",expanded=True):
            st.caption("Provisional or current deductions and flags")
            cols = st.columns(3)
            for n,k in enumerate(flagged):
                if cols[n%3].button(k,key="jump_"+k):
                    state.jump=k
                    st.rerun()
        if reviewed:
            stats = summarize(reviewed)
            st.subheader("Reviewed answers only")
            for d in DIMENSIONS:
                st.write(f"{LABELS[d]} · **{stats[d]['mean']:.1%}**")
        if raw:
            st.download_button("Download saved grades",raw,"human_grades.json","application/json")
        st.caption("Local review file")
        st.code(str(DEST))

    a,g = answers[key],grades[key]
    if "notice" in state:
        st.success(state.pop("notice"))
    st.caption(f"{key}   /   {'REVIEWED' if g['human_reviewed'] else 'PENDING'}")
    st.subheader(a["question"])
    if key in ("Q62","Q63"):
        st.warning("Check Figure 5.1 on printed page 35. Flattened text loses the stage boundaries.")
    left,right = st.columns([1.45,1],gap="large")
    with left:
        st.markdown("#### Generated answer")
        st.markdown(a["answer"])
        st.divider()
        st.markdown("#### Reference answer")
        st.write(a["reference_answer"])
        for point in a["key_points"]:
            st.write("• "+point)
        if a.get("grading_note"):
            st.info(a["grading_note"])
        st.markdown("#### Retrieved evidence")
        st.caption("Sufficient chunk sets: "+str(a["evidence_sets"])+
                   " · Supporting: "+str(a.get("supporting_chunks",[])))
        for source in a["sources"]:
            num = source["source_number"]
            cited = num in a.get("cited_numbers",[])
            pages = ", ".join(map(str,source["pages"]))
            title = f"Source {num} · Chunk {source['chunk_index']} · Pages {pages}"
            with st.expander(title+(" · cited" if cited else ""),expanded=cited):
                st.text(source["content"])

    with right:
        st.markdown("#### Your assessment")
        st.caption("Values start from the provisional grades. Verify each score against the evidence.")
        with st.expander("Rubric and original assessment"):
            for name in DIMENSIONS+FLAGS:
                st.write(f"**{LABELS[name]}** · {baseline['rubric'][name]}")
            st.write(initial[key]["reason"])
        with st.form("review_"+key):
            changes = {}
            for d in DIMENSIONS:
                changes[d] = st.radio(LABELS[d],[0.0,0.5,1.0],index=int(g[d]*2),
                    horizontal=True,key=key+d,help=baseline["rubric"][d])
            for flag in FLAGS:
                changes[flag] = st.checkbox(LABELS[flag],value=g[flag],key=key+flag)
            changes["reason"] = st.text_area("Grading rationale",g["reason"],height=120,key=key+"reason").strip()
            confirm = st.checkbox("I checked this answer, its scores and the cited evidence.",
                                  key=key+"confirmed")
            done = st.form_submit_button("Save reviewed & next",type="primary")
            draft = st.form_submit_button("Save draft / mark pending")
        if not (done or draft):
            state.displayed = (key,raw)
            return
        if done and not confirm:
            st.error("Confirm your review or save a draft.")
            return
        if not changes["reason"]:
            st.error("Enter a grading rationale.")
            return
        # Streamlit reruns the script on submit. Compare against the version
        # displayed when this form was opened, not only the latest read.
        if state.get("displayed") != (key,raw):
            st.error("The saved review changed. Reload this page before editing.")
            return
        g.update(changes,human_reviewed=bool(done),
                 updated_utc=datetime.now(timezone.utc).isoformat())
        sheet["review_method"]="Human edits of provisional grades. Only human_reviewed rows confirmed."
        try:
            commit(sheet,raw,answers)
        except (OSError,ValueError,KeyError) as err:
            st.error(f"Could not save. {err}")
            return
        remaining = [i for i in ids[pos+1:]+ids[:pos] if not grades[i]["human_reviewed"]]
        state.jump=remaining[0] if done and remaining else key
        state.notice=f"{key} saved as "+("reviewed." if done else "a pending draft.")
        st.rerun()


if __name__=="__main__":
    main()
