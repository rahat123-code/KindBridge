"""Integration tests use an isolated temporary SQLite file, never the demo database."""
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

scratch=tempfile.TemporaryDirectory()
os.environ['DATABASE_PATH']=str(Path(scratch.name)/'tests.db')
os.environ['EMBEDDING_MODE']='fallback'
os.environ.pop('LLM_API_KEY',None)
os.environ.pop('GOOGLE_MAPS_API_KEY',None)
os.environ['MAPS_MODE']='off'
from fastapi.testclient import TestClient
from .main import app, stamp, now
from .database import db
from .agents import intake_agent, matching_agent, delivery_agent

class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx=TestClient(app)
        cls.client=cls.ctx.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None,None,None)
        scratch.cleanup()
    def post(self,path,data,user=1):
        return self.client.post('/api'+path,json=data,headers={'X-User-Id':str(user)})
    def listing(self,kind='donation',quantity=5,ram=8,user=1):
        data=dict(kind=kind,title='Working laptops for students',description=f'Working laptops and computers with {ram} GB RAM and chargers for online classes.',category='Electronics',quantity=quantity,condition='Good',location='Koregaon Park, Pune',available_from=stamp(now()+timedelta(days=3)),available_to=stamp(now()+timedelta(days=3,hours=4)),ram_gb=ram,transport=True)
        result=self.post('/listings',data,user)
        self.assertEqual(result.status_code,201,result.text)
        return result.json()['id']
    def proposal(self,d,r,quantity=3,user=1,action='accept'):
        return self.post('/proposals',dict(donation_id=d,request_id=r,quantity=quantity,action=action),user)
    def booked(self):
        d=self.listing();r=self.listing('request',user=2)
        self.assertEqual(self.proposal(d,r).status_code,200)
        result=self.proposal(d,r,user=2)
        self.assertEqual(result.status_code,200,result.text)
        return d,r,result.json()['booking_id']
    def remaining(self,lid):
        with db() as c:return c.execute('SELECT remaining FROM listings WHERE id=?',(lid,)).fetchone()[0]
    def test_graphs_are_real_compiled_langgraph(self):
        for graph in [intake_agent,matching_agent,delivery_agent]:
            self.assertIn('__start__',graph.get_graph().nodes)
            self.assertGreater(len(graph.get_graph().nodes),3)
    def test_intake_extraction(self):
        result=self.post('/agents/intake',{'text':'I have two working laptops with 8 GB RAM and chargers.'})
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()['result']['quantity'],2)
        self.assertEqual(result.json()['result']['ram_gb'],8)
        self.assertTrue(result.json()['result']['questions'])
    def test_mutual_acceptance_and_partial_reservation(self):
        d=self.listing();r=self.listing('request',user=2)
        self.proposal(d,r)
        self.assertEqual(self.remaining(d),5)
        result=self.proposal(d,r,user=2)
        self.assertIn('booking_id',result.json())
        self.assertEqual(self.remaining(d),2)
        self.assertEqual(self.remaining(r),2)
        again=self.proposal(d,r,user=2)
        self.assertEqual(again.json()['booking_id'],result.json()['booking_id'])
        self.assertEqual(self.remaining(d),2)
    def test_minimum_specification_blocks_match(self):
        d=self.listing(ram=8);r=self.listing('request',ram=16,user=2)
        self.assertEqual(self.proposal(d,r).status_code,409)
    def test_cannot_accept_as_other_user(self):
        d=self.listing();r=self.listing('request',user=2)
        self.assertEqual(self.proposal(d,r,user=3).status_code,403)
    def test_quantity_cannot_change_after_first_acceptance(self):
        d=self.listing();r=self.listing('request',user=2)
        self.proposal(d,r,quantity=2)
        self.assertEqual(self.proposal(d,r,quantity=3,user=2).status_code,409)
    def test_cancel_releases_inventory_once(self):
        d,r,b=self.booked()
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'cancel'}).status_code,200)
        self.assertEqual(self.remaining(d),5)
        self.assertEqual(self.remaining(r),5)
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'cancel'}).status_code,409)
        self.assertEqual(self.remaining(d),5)
    def test_cancelled_pair_can_rematch_with_fresh_acceptances(self):
        d,r,b=self.booked()
        self.post(f'/bookings/{b}/actions',{'action':'cancel'})
        result=self.proposal(d,r)
        self.assertEqual(result.status_code,200,result.text)
        self.assertNotIn('booking_id',result.json())
        result=self.proposal(d,r,user=2)
        self.assertEqual(result.status_code,200,result.text)
        self.assertNotEqual(result.json()['booking_id'],b)
        self.assertEqual(self.remaining(d),2)

    def test_pickup_receipt_permissions_and_label(self):
        d,r,b=self.booked()
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'deliver'},2).status_code,409)
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'pickup'},2).status_code,409)
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'pickup'}).status_code,200)
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'cancel'}).status_code,409)
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'deliver'},2).status_code,200)
        self.assertEqual(self.remaining(d),2)
        with db() as c:self.assertEqual(c.execute('SELECT label FROM bookings WHERE id=?',(b,)).fetchone()[0],1)
    def test_failed_after_pickup_does_not_relist(self):
        d,r,b=self.booked()
        self.post(f'/bookings/{b}/actions',{'action':'pickup'})
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'fail','note':'Vehicle breakdown'}).status_code,200)
        self.assertEqual(self.remaining(d),2)
        self.assertEqual(self.post(f'/bookings/{b}/actions',{'action':'cancel'}).status_code,409)
        with db() as c:self.assertIsNone(c.execute('SELECT label FROM bookings WHERE id=?',(b,)).fetchone()[0])
    def test_competing_reservations_never_oversell(self):
        d=self.listing(quantity=3);r1=self.listing('request',quantity=3,user=2);r2=self.listing('request',quantity=3,user=3)
        self.proposal(d,r1);self.proposal(d,r2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda args:self.proposal(d,args[0],user=args[1]),[(r1,2),(r2,3)]))
        self.assertEqual(sorted(r.status_code for r in results),[200,409])
        self.assertEqual(self.remaining(d),0)
    def test_bad_dates_and_ram_contradiction(self):
        body=dict(kind='donation',title='Laptop',description='Working laptop with 16 GB RAM',category='Electronics',quantity=1,condition='Good',location='Koregaon Park, Pune',available_from=stamp(now()+timedelta(days=3)),available_to=stamp(now()+timedelta(days=4)),ram_gb=8)
        self.assertEqual(self.post('/listings',body).status_code,422)
        body['ram_gb']=16;body['available_to']=body['available_from']
        self.assertEqual(self.post('/listings',body).status_code,422)
    def test_pickup_timezone_normalized_to_utc(self):
        from datetime import datetime
        self.assertEqual(stamp(datetime.fromisoformat('2026-11-06T10:00:00+05:30')), '2026-11-06T04:30:00Z')

    def test_notifications_isolated(self):
        result=self.client.get('/api/notifications',headers={'X-User-Id':'3'})
        self.assertEqual(result.status_code,200)
        self.assertTrue(all(n['user_id']==3 for n in result.json()))

    def coord(self,bid,action,user=1,**kwargs):
        return self.post(f'/bookings/{bid}/coordination',{'action':action,**kwargs},user)

    def booking_row(self,bid):
        with db() as c:return dict(c.execute('SELECT * FROM bookings WHERE id=?',(bid,)).fetchone())

    def test_transport_only_responsible_party_can_commit(self):
        d,r,b=self.booked()
        self.assertEqual(self.coord(b,'plan_transport',responsibility='recipient_collects').status_code,403)
        result=self.coord(b,'plan_transport',user=2,responsibility='recipient_collects',vehicle_type='van',driver_name='Demo driver',vehicle_capacity=1)
        self.assertEqual(result.status_code,200,result.text)
        self.assertIn('capacity',[r['code'] for r in result.json()['assessment']['risk_factors']])
        saved=self.booking_row(b)
        self.assertEqual(saved['transport_responsibility'],'recipient_collects')
        self.assertEqual(saved['transport_verified_by'],2)

    def test_request_and_confirm_availability(self):
        _,_,b=self.booked()
        self.assertEqual(self.coord(b,'request_confirmation').status_code,200)
        self.assertEqual(self.booking_row(b)['recipient_confirmed'],0)
        result=self.coord(b,'reassess')
        self.assertIn('availability',[r['code'] for r in result.json()['assessment']['risk_factors']])
        self.assertEqual(self.coord(b,'confirm_availability',user=2).status_code,200)
        self.assertEqual(self.booking_row(b)['recipient_confirmed'],1)

    def test_reschedule_requires_other_party_and_keeps_original_snapshot(self):
        _,_,b=self.booked();before=self.booking_row(b)
        proposed_start=stamp(now()+timedelta(days=4));proposed_end=stamp(now()+timedelta(days=4,hours=6))
        result=self.coord(b,'propose_window',pickup_from=proposed_start,pickup_to=proposed_end)
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(self.booking_row(b)['pickup_from'],before['pickup_from'])
        with db() as c:pid=c.execute("SELECT id FROM schedule_proposals WHERE booking_id=? AND status='pending'",(b,)).fetchone()[0]
        self.assertEqual(self.coord(b,'accept_window',proposal_id=pid).status_code,403)
        accepted=self.coord(b,'accept_window',user=2,proposal_id=pid)
        self.assertEqual(accepted.status_code,200,accepted.text)
        after=self.booking_row(b)
        self.assertEqual(after['pickup_from'],proposed_start)
        self.assertEqual(after['features'],before['features'])
        self.assertEqual(__import__('json').loads(after['last_features'])[4],6)
        self.assertEqual(self.coord(b,'accept_window',user=2,proposal_id=pid).status_code,409)

    def test_driving_distance_preference_is_checked_at_acceptance(self):
        from unittest.mock import patch
        d=self.listing();r=self.listing('request',user=2)
        with patch('backend.main.route_metrics',return_value={'source':'google_maps','distance_km':45}):
            result=self.proposal(d,r)
        self.assertEqual(result.status_code,409)
        self.assertEqual(self.remaining(d),5)

    def test_declined_window_preserves_agreed_time(self):
        _,_,b=self.booked();before=self.booking_row(b)
        self.coord(b,'propose_window',pickup_from=stamp(now()+timedelta(days=4)),pickup_to=stamp(now()+timedelta(days=4,hours=2)))
        with db() as c:pid=c.execute("SELECT id FROM schedule_proposals WHERE booking_id=? AND status='pending'",(b,)).fetchone()[0]
        self.assertEqual(self.coord(b,'decline_window',user=2,proposal_id=pid).status_code,200)
        self.assertEqual(self.booking_row(b)['pickup_from'],before['pickup_from'])

    def test_low_probability_is_never_a_cancellation(self):
        from unittest.mock import patch
        d,_,b=self.booked();remaining=self.remaining(d)
        with patch('backend.intelligence.predictor.predict',return_value=.3):
            response=self.coord(b,'reassess')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['assessment']['probability'],.3)
        self.assertEqual(response.json()['assessment']['risk_level'],'high')
        self.assertEqual(self.booking_row(b)['status'],'Confirmed')
        self.assertEqual(self.remaining(d),remaining)

    def test_google_route_features_are_transient_not_training_snapshots(self):
        from unittest.mock import patch
        import json
        _,_,b=self.booked();before=self.booking_row(b)
        mock_route={'source':'google_maps','distance_km':35,'duration_minutes':180,'static_duration_minutes':60,'delay_minutes':120}
        with patch('backend.main.route_metrics',return_value=mock_route),patch('backend.intelligence.predictor.predict',return_value=.3) as model:
            result=self.coord(b,'reassess',include_traffic=True)
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(model.call_args.args[0][8],180)
        self.assertEqual(model.call_args.args[0][9],2)
        saved=self.booking_row(b)
        self.assertEqual(saved['features'],before['features'])
        self.assertEqual(saved['distance'],before['distance'])
        self.assertEqual(len(json.loads(saved['last_features'])),8)
        self.assertNotIn('traffic',[r['code'] for r in json.loads(saved['risk_factors'])])
        self.assertEqual(result.json()['route'],mock_route)

    def test_simulated_route_explicit_and_unauthorized_access_denied(self):
        d,r,b=self.booked()
        self.assertEqual(self.coord(b,'reassess',user=3).status_code,403)
        preview=self.post('/routes/preview',{'donation_id':d,'request_id':r,'simulate':True})
        self.assertEqual(preview.status_code,200,preview.text)
        self.assertEqual(preview.json()['route']['source'],'simulated')
        self.assertEqual(self.post('/routes/preview',{'donation_id':d,'request_id':r},3).status_code,403)

    def test_no_replanning_after_handover(self):
        _,_,b=self.booked();self.post(f'/bookings/{b}/actions',{'action':'pickup'})
        self.assertEqual(self.coord(b,'plan_transport',responsibility='donor_delivers').status_code,409)
        self.assertEqual(self.coord(b,'propose_window',pickup_from=stamp(now()+timedelta(days=4)),pickup_to=stamp(now()+timedelta(days=5))).status_code,409)

    def test_timeout_escalates_without_releasing_items(self):
        from .main import run_reminders_once
        d,_,b=self.booked();reserved=self.remaining(d)
        with db(True) as c:c.execute('UPDATE bookings SET pickup_from=?,pickup_to=?,recipient_confirmed=0 WHERE id=?',(stamp(now()-timedelta(hours=2)),stamp(now()-timedelta(hours=1)),b))
        run_reminders_once();run_reminders_once()
        saved=self.booking_row(b)
        self.assertEqual(saved['manual_review'],1)
        self.assertEqual(saved['status'],'Confirmed')
        self.assertEqual(self.remaining(d),reserved)
        with db() as c:count=c.execute("SELECT count(*) FROM notifications WHERE booking_id=? AND title='Manual coordination needed'",(b,)).fetchone()[0]
        self.assertEqual(count,2)  # once per participant, not once per timer run

    def test_assessment_rejects_concurrent_booking_changes(self):
        from unittest.mock import patch
        _,_,b=self.booked()
        def changed(*args,**kwargs):
            with db(True) as c:c.execute('UPDATE bookings SET assessment_version=assessment_version+1 WHERE id=?',(b,))
            return {'source':'unavailable'}
        with patch('backend.main.route_metrics',side_effect=changed):
            result=self.coord(b,'reassess',include_traffic=True)
        self.assertEqual(result.status_code,409)


class RoutingTests(unittest.TestCase):
    def test_osrm_contract_cache_and_no_google_calls(self):
        from unittest.mock import patch,Mock
        from . import routing
        routing._osrm_cache.clear()
        response=Mock();response.json.return_value={'code':'Ok','routes':[{'distance':8400,'duration':1260}]}
        with patch.dict(os.environ,{'MAPS_MODE':'osrm','GOOGLE_MAPS_API_KEY':'fake-unused'}),patch.object(routing,'_osrm_last_request',None),patch('backend.routing.httpx.get',return_value=response) as get,patch('backend.routing.httpx.post') as google:
            first=routing.route_metrics({'lat':18.53,'lon':73.84},{'lat':18.50,'lon':73.80},stamp(now()+timedelta(days=1)))
            second=routing.route_metrics({'lat':18.53,'lon':73.84},{'lat':18.50,'lon':73.80},stamp(now()+timedelta(days=2)))
        self.assertEqual(first['source'],'osrm');self.assertEqual(first['distance_km'],8.4);self.assertEqual(first['duration_minutes'],21)
        self.assertIsNone(first['delay_minutes']);self.assertFalse(first['traffic_available']);self.assertTrue(second['cache_hit'])
        self.assertNotEqual(first['departure_time'],second['departure_time'])
        self.assertEqual(get.call_count,1);google.assert_not_called()
        self.assertIn('73.84,18.53;73.8,18.5',get.call_args.args[0])
        self.assertIn('Kindred',get.call_args.kwargs['headers']['User-Agent'])
        self.assertIn('openstreetmap.org',first['navigation_url'])

    def test_osrm_limits_new_requests_but_serves_cached_route(self):
        from unittest.mock import patch,Mock
        from . import routing
        routing._osrm_cache.clear()
        response=Mock();response.json.return_value={'code':'Ok','routes':[{'distance':8400,'duration':1260}]}
        with patch.dict(os.environ,{'MAPS_MODE':'osrm'}),patch.object(routing,'_osrm_last_request',None),patch('backend.routing.time.monotonic',return_value=10),patch('backend.routing.httpx.get',return_value=response) as get:
            origin={'lat':18.53,'lon':73.84};destination={'lat':18.50,'lon':73.80};depart=stamp(now()+timedelta(days=1))
            routing.route_metrics(origin,destination,depart)
            limited=routing.route_metrics(origin,{'lat':18.55,'lon':73.82},depart)
            cached=routing.route_metrics(origin,destination,depart)
        self.assertEqual(limited['source'],'unavailable');self.assertIn('one request per second',limited['note']);self.assertTrue(cached['cache_hit']);self.assertEqual(get.call_count,1)

    def test_osrm_expired_cache_is_refreshed(self):
        from unittest.mock import patch,Mock
        from . import routing
        routing._osrm_cache.clear()
        response=Mock();response.json.return_value={'code':'Ok','routes':[{'distance':8400,'duration':1260}]}
        with patch.dict(os.environ,{'MAPS_MODE':'osrm'}),patch.object(routing,'_osrm_last_request',None),patch('backend.routing.time.monotonic',side_effect=[10,911]),patch('backend.routing.httpx.get',return_value=response) as get:
            origin={'lat':18.53,'lon':73.84};destination={'lat':18.50,'lon':73.80};depart=stamp(now()+timedelta(days=1))
            routing.route_metrics(origin,destination,depart)
            result=routing.route_metrics(origin,destination,depart)
        self.assertFalse(result['cache_hit']);self.assertEqual(get.call_count,2)

    def test_osrm_no_route_bad_data_and_failure_are_explicit(self):
        import httpx
        from unittest.mock import patch,Mock
        from . import routing
        for body in [{'code':'NoRoute','routes':[]},{'code':'Ok','routes':[{'duration':10}]},{'code':'Ok','routes':[{'distance':float('nan'),'duration':10}]}]:
            routing._osrm_cache.clear();response=Mock();response.json.return_value=body
            with patch.dict(os.environ,{'MAPS_MODE':'osrm'}),patch.object(routing,'_osrm_last_request',None),patch('backend.routing.httpx.get',return_value=response):
                result=routing.route_metrics({'lat':18.53,'lon':73.84},{'lat':18.50,'lon':73.80},stamp(now()+timedelta(days=1)))
            self.assertEqual(result['source'],'unavailable');self.assertIsNone(result['duration_minutes'])
        routing._osrm_cache.clear()
        with patch.dict(os.environ,{'MAPS_MODE':'osrm'}),patch.object(routing,'_osrm_last_request',None),patch('backend.routing.httpx.get',side_effect=httpx.TimeoutException('internal')):
            result=routing.route_metrics({'lat':18.53,'lon':73.84},{'lat':18.50,'lon':73.80},stamp(now()+timedelta(days=1)))
        self.assertEqual(result['source'],'unavailable');self.assertIsNone(result['duration_minutes'])

    def test_demo_mode_never_calls_google_even_if_a_key_exists(self):
        from unittest.mock import patch
        from .routing import route_metrics
        with patch.dict(os.environ,{'MAPS_MODE':'demo','GOOGLE_MAPS_API_KEY':'fake-do-not-call'}),patch('backend.routing.httpx.post') as provider:
            result=route_metrics({'lat':18.53,'lon':73.84},{'lat':18.50,'lon':73.80},stamp(now()+timedelta(days=1)))
        self.assertEqual(result['source'],'simulated')
        self.assertIsNotNone(result['duration_minutes'])
        provider.assert_not_called()

    def test_no_key_means_no_provider_request(self):
        from unittest.mock import patch
        from .routing import route_metrics
        with patch.dict(os.environ,{'MAPS_MODE':'auto','GOOGLE_MAPS_API_KEY':''}),patch('backend.routing.httpx.post') as post:
            result=route_metrics({'lat':18.5,'lon':73.8},{'lat':18.6,'lon':73.9},stamp(now()+timedelta(days=1)))
        self.assertEqual(result['source'],'straight_line');self.assertIsNone(result['duration_minutes']);post.assert_not_called()

    def test_routes_api_contract_and_past_departure(self):
        from unittest.mock import patch,Mock
        from .routing import route_metrics,ROUTES_URL
        response=Mock();response.json.return_value={'routes':[{'distanceMeters':14500,'duration':'2700s','staticDuration':'1800s'}]}
        with patch.dict(os.environ,{'MAPS_MODE':'auto','GOOGLE_MAPS_API_KEY':'fake-test-key'}),patch('backend.routing.httpx.post',return_value=response) as post:
            result=route_metrics({'lat':18.5,'lon':73.8},{'lat':18.6,'lon':73.9},stamp(now()-timedelta(hours=2)))
        self.assertEqual(result['source'],'google_maps');self.assertEqual(result['distance_km'],14.5);self.assertEqual(result['duration_minutes'],45);self.assertEqual(result['delay_minutes'],15)
        self.assertTrue(result['departure_adjusted'])
        self.assertEqual(post.call_args.args[0],ROUTES_URL)
        self.assertEqual(post.call_args.kwargs['json']['routingPreference'],'TRAFFIC_AWARE_OPTIMAL')
        self.assertEqual(post.call_args.kwargs['json']['trafficModel'],'BEST_GUESS')
        self.assertNotIn('fake-test-key',str(result))

    def test_provider_budget_limits_calls_without_caching_results(self):
        from unittest.mock import patch
        from fastapi import HTTPException
        from .main import checked_route,_route_calls
        _route_calls.pop(999,None)
        with patch.dict(os.environ,{'MAPS_MODE':'auto','GOOGLE_MAPS_API_KEY':'fake'}),patch('backend.main.route_metrics',return_value={'source':'google_maps'}) as provider:
            for _ in range(6):checked_route(999,{}, {},'unused')
            with self.assertRaises(HTTPException) as error:checked_route(999,{}, {},'unused')
            self.assertEqual(error.exception.status_code,429)
            self.assertEqual(provider.call_count,6)
            checked_route(999,{}, {},'unused',simulate=True)
            self.assertEqual(provider.call_count,7)
        _route_calls.pop(999,None)

    def test_provider_errors_and_malformed_response_fall_back(self):
        import httpx
        from unittest.mock import patch,Mock
        from .routing import route_metrics
        for content in [{'routes':[]},{'routes':[{'duration':'broken'}]},{'routes':[{'duration':'NaNs','staticDuration':'1s','distanceMeters':1}]}]:
            response=Mock();response.json.return_value=content
            with patch.dict(os.environ,{'MAPS_MODE':'auto','GOOGLE_MAPS_API_KEY':'fake'}),patch('backend.routing.httpx.post',return_value=response):
                result=route_metrics({'lat':18.5,'lon':73.8},{'lat':18.6,'lon':73.9},stamp(now()+timedelta(days=1)))
            self.assertEqual(result['source'],'unavailable');self.assertIsNone(result['duration_minutes'])
        with patch.dict(os.environ,{'MAPS_MODE':'auto','GOOGLE_MAPS_API_KEY':'fake'}),patch('backend.routing.httpx.post',side_effect=httpx.TimeoutException('secret provider detail')):
            result=route_metrics({'lat':18.5,'lon':73.8},{'lat':18.6,'lon':73.9},stamp(now()+timedelta(days=1)))
        self.assertEqual(result['source'],'unavailable');self.assertNotIn('secret',str(result))

if __name__=='__main__':unittest.main(verbosity=2)
