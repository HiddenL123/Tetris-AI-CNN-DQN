"""Read-only audit of existing decisions; never searches or changes a move."""
import numpy as np


def decision_payload(env,model,entries,values,selected,predicted,total,stage,search_mode='legacy_filtered'):
    action,state_and_path=entries[selected]
    state,path=state_and_path
    def move(a,seq):
        return dict(origin=list(map(int,a[0])),rotation=int(a[1]),
                    use_hold=bool(a[2]),last_move=a[3],sequence=list(seq))
    def score(v):
        return float(v) if np.isfinite(v) else None
    return dict(stage=stage,search_mode=search_mode,
                model_class=type(model).__name__,
                architecture=getattr(model,'architecture',None),
                observation_version=env.observation_version,
                recovery_weight=env.recovery_weight,
                input_board=np.asarray(env.board[2:]).tolist(),
                current_piece=int(env.current_piece),
                current_origin=list(map(int,env.current_pos)),
                current_rotation=int(env.current_rotation),
                hold=int(env.held_piece),queue=list(map(int,env.queue)),
                hold_used=bool(env.hold_used),
                candidate_count_before_filter=int(total),
                candidate_count_scored=len(entries),
                excluded_softdrop=(None if search_mode=='hard_drop_only' else int(total-len(entries))),
                evaluated_rotations={str(r):sum(int(a[1])==r for a,_ in entries) for r in (0,90,180,270)},
                selected_index=int(selected),
                selected_move=move(action,path),
                selected_score=score(values[selected]),
                selected_input=dict(board=np.asarray(state[0]).tolist(),
                                    scalars=np.asarray(state[1]).tolist(),
                                    action_features=np.asarray(state[2]).tolist()),
                scored_moves=[dict(**move(a,v[1]),score=score(q))
                              for (a,v),q in zip(entries,values)],
                predicted_board=np.asarray(predicted.board[2:]).tolist(),
                predicted_combo=int(predicted.combo),
                predicted_back_to_back=int(predicted.back_to_back),
                predicted_topout=bool(predicted.game_over))


def compare_boards(predicted,observed):
    expected=np.asarray(predicted)
    actual=np.asarray(observed)
    if expected.shape!=(20,10) or actual.shape!=(20,10):
        raise ValueError('Expected two 20x10 visible boards')
    changed=np.argwhere(expected!=actual)
    return dict(expected_board=expected.tolist(),observed_board=actual.tolist(),
                equal=not len(changed),different_cells=int(len(changed)),
                differences=[dict(row=int(r),column=int(c),
                                  expected=int(expected[r,c]),observed=int(actual[r,c]))
                             for r,c in changed])


def compare_after_garbage(predicted, observed, holes):
    """Explain differences caused by verified inserted rows without changing play.

    Never discard hidden occupancy to make an otherwise wrong move match.
    Raw board comparisons are still retained by the caller.
    """
    expected=np.asarray(predicted)
    actual=np.asarray(observed)
    if expected.shape!=(20,10) or actual.shape!=(20,10):
        raise ValueError('Expected two 20x10 visible boards')
    holes=tuple(holes)
    n=len(holes)
    if n>20 or any(not isinstance(h,(int,np.integer)) or not 0<=h<10 for h in holes):
        raise ValueError('Invalid garbage holes')
    if n and np.any(expected[:n]):
        return dict(equal=False,comparable=False,reason='Predicted stack would lose visible occupied cells')
    if n:
        rows=np.ones((n,10),dtype=expected.dtype)
        rows[np.arange(n),list(holes)]=0
        expected=np.vstack((expected[n:],rows))
    return dict(comparable=True,**compare_boards(expected,actual))


def safe_emit(audit,kind,payload):
    """Debug failures must not alter the existing control decision."""
    if audit is not None:
        try:
            audit(kind,**payload())
        except Exception as error:
            # Report a serialization failure if the event sink is still usable.
            try:
                audit('audit_error', original_event=kind, message=str(error))
            except Exception:
                pass
