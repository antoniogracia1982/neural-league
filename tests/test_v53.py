"""V5.3: gestora adaptativa, hitos multihorizonte y operaciones visibles."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from config import Config
from market import BAR_MS
from neural import Policy
from storage_v5 import StorageV5
from manager import PortfolioManager, FEATURES
import adaptive_manager as am
import counterfactual as cf


class AdaptiveV53(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.patch=patch('config.DATA',Path(self.tmp.name));self.patch.start()
        self.cfg=replace(Config(mode='demo'),history_bars=400,train_bars=200,
                         max_active=20,max_shadow=80,max_corr=1.,manager_horizon_bars=12)
        self.db=StorageV5(self.cfg)
        self.bars=[dict(ts=1_800_000_000_000+i*BAR_MS,open=100.,high=101.,low=99.,close=100.,volume=100.) for i in range(400)]
        self.bar=self.bars[-1]['ts']
        self.db.publish_market(self.bars,'TEST')
        self.db.set_meta('last_processed_candle',self.bar)
        self.rid,_=self.db.round_start(1,self.bars)
    def tearDown(self):
        self.db.close();self.patch.stop();self.tmp.cleanup()
    def model(self,action=0):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(3))
        for v in p.p.values():v.fill(0)
        p.p['bp'][action]=10.
        stats=dict(pnl=1.,drawdown=.01,trades=12,score=1.)
        return self.db.add_model(self.rid,42,None,p,stats,stats,True,np.arange(200),self.bar)
    def test_pnl_open_positions_mark_and_closed_hours(self):
        top=self.model(0);shadow=self.model(0)
        self.db.promote(top);self.db.add_shadow(shadow)
        a=self.db.account(self.db.model(top));self.db.attach_account(top,a)
        a.open('LONG',100.,100.,self.bar);self.db.persist_account(self.db.model(top),a,100,100,self.bar,0)
        b=self.db.shadow_account(self.db.model(shadow));self.db.attach_shadow(shadow,b)
        b.open('SHORT',100,100,self.bar);self.db.persist_shadow(shadow,b,100,100,self.bar,0)
        self.db.record_quote(dict(ts=self.bar+1000,bid=110.,ask=110.,source='TEST'))
        original=self.db.total_equity()
        t=self.db.page('positions');q=self.db.page('shadow_positions')
        self.assertEqual(t['total'],1);self.assertEqual(q['total'],1)
        self.assertEqual(t['rows'][0]['opened_ts'],self.bar)
        self.assertGreater(t['rows'][0]['estimated_net'],0)
        self.assertLess(q['rows'][0]['estimated_net'],0)
        self.assertAlmostEqual(self.db.total_equity(),original) # solo lectura
        a.close(None,110,110,self.bar+BAR_MS,'POLITICA_NEURONAL')
        self.db.persist_account(self.db.model(top),a,110,110,self.bar+BAR_MS,0)
        t=self.db.page('trades')['rows'][0]
        self.assertEqual(t['opened_ts'],self.bar)
        self.assertEqual(t['closed_ts'],self.bar+BAR_MS)
        self.assertEqual(self.db.page('positions')['total'],0)
    def test_features_reward_profit_not_smooth_losses(self):
        mid=self.model();self.db.promote(mid)
        for i in range(73):
            self.db.db.execute('INSERT INTO observations(model_id,candle_ts,equity) VALUES(?,?,?)',
                               (mid,self.bar+(i+1)*BAR_MS,100.-.05*i))
        f=am.features(self.db,self.db.model(mid),list(self.db.active()),PortfolioManager(self.db).corr)
        self.assertEqual(len(f),len(FEATURES))
        self.assertLess(f[10],0)  # suavidad 72 negativa para pérdidas suaves
        self.assertLess(f[7],0)   # retorno reciente también negativo
    def test_legacy_samples_not_reinterpreted(self):
        mid=self.model();
        for i in range(15):
            self.db.db.execute('''INSERT INTO manager_samples(model_id,created_ms,start_ts,due_ts,venue,start_equity,features,learned_reward,resolved_ms,resolution)
             VALUES(?,?,?,?,?,?,?,?,?,?)''',(mid,i,self.bar+i*BAR_MS,self.bar+(i+12)*BAR_MS,'shadow',100,'[1,1,1]',2.,123,'RAMA_CONTINUA'))
        mgr=PortfolioManager(self.db)
        self.assertEqual(mgr._fit()[2],0)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM manager_samples').fetchone()[0],15)
    def test_age_can_have_negative_learned_coefficient(self):
        # La V5.2 imponía coeficiente positivo: aquí dejamos aprender evidencia adversa.
        mid=self.model()
        age_index=FEATURES.index('velas_efectivas')
        for i in range(30):
            f=[0.]*len(FEATURES);f[0]=1.;f[age_index]=i/30.
            y=-2.*f[age_index]
            self.db.db.execute('''INSERT INTO manager_samples
                (model_id,created_ms,start_ts,due_ts,venue,start_equity,features,learned_reward,resolved_ms,resolution)
                VALUES(?,?,?,?,?,?,?,?,?,?)''',
                (mid,i,self.bar+i*BAR_MS,self.bar+(i+12)*BAR_MS,'shadow',100,__import__('json').dumps(f),y,5000,'RAMA_CONTINUA'))
        result=am.fit_predictor(self.db)
        self.assertTrue(result['trained'])
        self.assertLess(result['weights'][age_index],0)

    def test_all_twenty_top_eligible_not_reserved(self):
        ids=[self.model() for _ in range(20)]
        for mid in ids:self.db.promote(mid)
        self.db.db.execute("UPDATE models SET observed_bars=20 WHERE status='active'")
        cand=self.model();self.db.add_shadow(cand)
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=24,closed=4,equity=110 WHERE model_id=?',(cand,))
        mgr=PortfolioManager(self.db)
        eligible=[]
        for m in self.db.active():
            entry=self.db.db.execute('SELECT entry_bars FROM top_memberships WHERE model_id=?',(m['id'],)).fetchone()
            if m['observed_bars']-entry['entry_bars']>=self.cfg.manager_min_tenure_bars:eligible.append(m['id'])
        self.assertEqual(len(eligible),20)
        mgr.evaluate()
        self.assertTrue(self.db.db.execute("SELECT 1 FROM manager_requests WHERE action IN ('REPLACE_TOP','OBSERVE_TOP')").fetchone())
    def test_historical_memory_is_bounded_and_persistent(self):
        import json
        mid=self.model()
        for i in range(30):
            f=[0.]*len(FEATURES);f[0]=1.;f[8]=i/100.
            cur=self.db.db.execute('''INSERT INTO manager_samples
                (model_id,created_ms,start_ts,due_ts,venue,start_equity,features,learned_reward,resolved_ms,resolution)
                VALUES(?,?,?,?,?,?,?,?,?,?)''',
                (mid,i,self.bar+i*BAR_MS,self.bar+(i+12)*BAR_MS,'top',100,json.dumps(f),i/100.,10000,'RAMA_CONTINUA'))
            am.remember_resolved(self.db,cur.lastrowid,capacity=8)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM manager_replay_memory').fetchone()[0],8)
        self.assertEqual(self.db.get_meta('manager_v53_memory_seen'), '30')
        first=[dict(r) for r in self.db.db.execute('SELECT * FROM manager_replay_memory ORDER BY slot')]
        self.db.close();self.db=StorageV5(self.cfg)
        second=[dict(r) for r in self.db.db.execute('SELECT * FROM manager_replay_memory ORDER BY slot')]
        self.assertEqual(first,second)
        self.assertTrue(am.training_rows(self.db))

    def test_horizons_12_72_288_same_branch(self):
        old=self.model(0);new=self.model(0);self.db.promote(old);self.db.add_shadow(new)
        for i in range(32):
            cf.start_swap(self.db,self.db.model(old),self.db.model(new),self.bar,100,100,
                          '[1,0,0]',0.,decision='KEEP')
        last=self.db.db.execute("SELECT id,due_ts FROM counterfactuals WHERE kind='swap' ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual(last['due_ts']-self.bar,288*BAR_MS)
        self.db.db.execute('DELETE FROM counterfactuals WHERE id!=?',(last['id'],))
        self.db.db.execute('DELETE FROM cf_horizon_results WHERE cf_id!=?',(last['id'],))
        candles=list(self.bars)
        for i in range(1,289):
            tick=self.bar+i*BAR_MS
            candles.append(dict(ts=tick,open=100.,high=100.,low=100.,close=100.,volume=100.))
            cf.advance(self.db,dict(ts=tick+1,bid=100.,ask=100.),tick,candles)
        results=[dict(r) for r in self.db.db.execute('SELECT * FROM cf_horizon_results ORDER BY horizon_bars')]
        self.assertEqual([r['horizon_bars'] for r in results],[12,72,288])
        self.assertEqual(self.db.db.execute('SELECT state FROM counterfactuals WHERE id=?',(last['id'],)).fetchone()[0],'resolved')
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM trades').fetchone()[0],0)
        self.assertAlmostEqual(self.db.total_equity(),5000.)
    def test_no_labels_when_missing_candles(self):
        old=self.model();new=self.model();self.db.promote(old);self.db.add_shadow(new)
        cf.start_swap(self.db,self.db.model(old),self.db.model(new),self.bar,100,100,'[1]',0.)
        with self.assertRaises(ValueError):
            cf.advance(self.db,dict(ts=self.bar+BAR_MS,bid=100.,ask=100.),self.bar+BAR_MS,None)
        self.assertEqual(self.db.db.execute('SELECT state FROM counterfactuals').fetchone()[0],'pending')


if __name__=='__main__':unittest.main()
