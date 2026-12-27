"""Add independent two-tile view options. Keep the original image available for the reverse orders."""
from policy76 import build76
from make_runner import build,replace
def latest():
    f=build76()
    replace(f,'launch.py',"extras={'V76_REVIEW'", "extras={'V76_CAST_DETAIL','V76_CAST_CONFIRM','V76_REVIEW'")
    replace(f,'harness/visual_recheck.py',"    if os.getenv('V71_IMAGES')!='1':return None",
      """    if os.getenv('V71_IMAGES')!='1' and not (role=='cast' and (os.getenv('V76_CAST_DETAIL')=='1' or os.getenv('V76_CAST_CONFIRM')=='1')):return None""")
    p='harness/solvers.py'
    replace(f,p,'''        res = await score_cast_ensemble(
            session.call_score, raw_prompt, image, names=names, excluded=blocked,''','''        observed=image
        detail=False
        if (self.cast_ensemble and image and os.getenv('V76_CAST_DETAIL')=='1' and
            session.state.get('phase') not in ('preview','buzz') and len(session.state.get('tiles')or())in (2,3)):
            gen=session.generation_id
            tiles=tuple(session.state.get('tiles')or())
            view=await review_view(session,'cast','primary_detail',started+.55)
            if not session.is_current(gen) or session.opponent_active or session.state.get('image')is not image or tuple(session.state.get('tiles')or())!=tiles:return None
            if view:observed=view[0];detail=True
        res = await score_cast_ensemble(
            session.call_score, raw_prompt, observed, names=names, excluded=blocked,''')
    replace(f,p,'''        alt = {"decision": "off", "valid_orders": 0}''','''        if detail:note(session,'visual_result',task='cast',status='ok' if res.valid_orders==3 else 'incomplete',branch='primary')
        alt = {"decision": "off", "valid_orders": 0}''')
    replace(f,p,'''        if not base.disagreement or base.probs[base.best_name] >= 0.60:''','''        challenge=os.getenv('V76_CAST_CONFIRM')=='1' and len(state.get('tiles')or())in (2,3)
        if (not base.disagreement and not challenge) or base.probs[base.best_name] >= 0.60:''')
    replace(f,p,'''        if os.getenv("V71_IMAGES")=="1":
            gen=session.generation_id
            view=await review_view(session,"cast","three_orders_disagree",now+budget)''','''        if (os.getenv("V71_IMAGES")=="1" or challenge) and os.getenv("V76_CAST_DETAIL")!="1":
            gen=session.generation_id
            view=await review_view(session,"cast","complementary_orders",now+budget)''')
    return f
if __name__=='__main__':build('roles77',latest())
