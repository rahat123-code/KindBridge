import asyncio
import json
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal
from collections import defaultdict, deque
from threading import Lock
import time
import os

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from .database import db, init_db
from . import intelligence
from .agents import intake_agent, matching_agent, delivery_agent
from .routing import route_metrics, maps_status

LOCATIONS = {
    'Koregaon Park, Pune':(18.5362,73.8939),
    'Kothrud, Pune':(18.5074,73.8077),
    'Baner, Pune':(18.5590,73.7868),
    'Shivajinagar, Pune':(18.5308,73.8475),
    'Viman Nagar, Pune':(18.5679,73.9143),
    'Hadapsar, Pune':(18.5089,73.9260),
}
_route_calls=defaultdict(deque)
_route_lock=Lock()
def checked_route(uid,*args,simulate=False,**kwargs):
    if not simulate and os.getenv('MAPS_MODE','auto')=='auto' and os.getenv('GOOGLE_MAPS_API_KEY'):
        with _route_lock:
            calls=_route_calls[uid];instant=time.monotonic()
            while calls and calls[0]<instant-60:calls.popleft()
            if len(calls)>=6:raise HTTPException(429,'Route preview limit reached. Wait a minute before trying again.')
            calls.append(instant)
    return route_metrics(*args,simulate=simulate,**kwargs)

def now(): return datetime.now(timezone.utc)
def stamp(dt=None): return (dt or now()).astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def parse(value): return datetime.fromisoformat(value.replace('Z','+00:00'))
def row(obj): return dict(obj) if obj else None

def user_id(x_user_id: int = Header(default=1)):
    with db() as c:
        user=c.execute('SELECT * FROM users WHERE id=?',(x_user_id,)).fetchone()
    if not user: raise HTTPException(401,'Unknown demo profile')
    return x_user_id

# Demo profiles are intentionally explicit; deploy with real authentication before public use.
from fastapi import Depends
Actor = Depends(user_id)

def notify(c,uid,title,body,booking=None,key=None):
    c.execute('INSERT OR IGNORE INTO notifications(user_id,title,body,booking_id,created_at,dedupe_key) VALUES(?,?,?,?,?,?)',(uid,title,body,booking,stamp(),key))

def log_run(agent,uid,trace):
    with db(True) as c:
        c.execute('INSERT INTO agent_runs(agent,user_id,trace,created_at) VALUES(?,?,?,?)',(agent,uid,json.dumps(trace),stamp()))

class ListingInput(BaseModel):
    kind: Literal['donation','request']
    title: str = Field(min_length=3,max_length=100)
    description: str = Field(min_length=12,max_length=2500)
    category: Literal['Electronics','Books','Clothes','Furniture']
    quantity: int = Field(ge=1,le=10000)
    condition: Literal['New','Like new','Good','Fair'] = 'Good'
    location: str
    available_from: datetime
    available_to: datetime
    ram_gb: int = Field(default=0,ge=0,le=1024)
    transport: bool = False
    max_distance: float = Field(default=30,ge=1,le=500)
    photo: str = Field(default='',max_length=2800000)
    @model_validator(mode='after')
    def validate_details(self):
        if self.location not in LOCATIONS: raise ValueError('Choose a supported Pune location')
        if self.available_from.tzinfo is None or self.available_to.tzinfo is None: raise ValueError('Pickup dates must include timezone')
        if self.available_to<=self.available_from: raise ValueError('Pickup end must be after start')
        if self.available_to<=now(): raise ValueError('Pickup window must be in the future')
        if self.photo and not re.match(r'^data:image/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$',self.photo): raise ValueError('Photo must be a JPEG, PNG, or WebP data URL')
        # Structured RAM cannot silently contradict the description.
        ram=re.search(r'(\d+)\s*gb',self.description,re.I)
        if self.category=='Electronics' and ram and int(ram[1])!=self.ram_gb:
            raise ValueError('RAM field must agree with the description')
        return self

def insert_listing(c,data,uid):
    d=data.model_dump()
    lat,lon=LOCATIONS[d['location']]
    d['available_from']=stamp(data.available_from)
    d['available_to']=stamp(data.available_to)
    d['photo']=data.photo
    embedding=json.dumps(intelligence.embed(d['title']+' '+d['description']))
    fields=['owner_id','kind','title','description','category','quantity','remaining','condition','location','lat','lon','available_from','available_to','ram_gb','transport','max_distance','photo','embedding']
    values=[uid,d['kind'],d['title'],d['description'],d['category'],d['quantity'],d['quantity'],d['condition'],d['location'],lat,lon,d['available_from'],d['available_to'],d['ram_gb'],int(d['transport']),d['max_distance'],d['photo'],embedding]
    return c.execute(f"INSERT INTO listings({','.join(fields)}) VALUES({','.join('?' for _ in fields)})",values).lastrowid

def seed():
    with db(True) as c:
        if c.execute('SELECT count(*) FROM users').fetchone()[0]: return
        c.executemany('INSERT INTO users VALUES(?,?,?,?)',[(1,'Alex Morgan','Community donor','AM'),(2,'Asha Foundation','Education & community NGO','AF'),(3,'Maya Shah','Community member','MS')])
        start=(now()+timedelta(days=2)).replace(hour=4,minute=30,second=0,microsecond=0)
        end=start+timedelta(hours=4)
        entries=[
            (1,'donation','A fresh start for two laptops','Two working Dell laptops with chargers and 8 GB RAM each, ready for students and online classes.','Electronics',2,'Good','Koregaon Park, Pune',8),
            (1,'donation','Stories looking for a new chapter','Twenty children’s story books and illustrated reading books for a school library.','Books',20,'Like new','Kothrud, Pune',0),
            (1,'donation','Warm layers, warmer hearts','Twelve clean winter jackets and warm clothes for adults. Freshly washed and ready to wear.','Clothes',12,'Good','Baner, Pune',0),
            (1,'donation','A seat at the table','Six sturdy wooden chairs in good condition for a community classroom.','Furniture',6,'Good','Shivajinagar, Pune',0),
            (2,'request','Computers for a brighter future','We need two computers with at least 8 GB RAM and chargers for students’ online classes.','Electronics',2,'Good','Viman Nagar, Pune',8),
            (2,'request','Help our little library grow','Our community library needs fifteen illustrated children’s reading books and story books.','Books',15,'Good','Shivajinagar, Pune',0),
            (2,'request','Winter essentials for our community','We need ten clean adult winter jackets and warm clothes for community members.','Clothes',10,'Good','Kothrud, Pune',0),
            (2,'request','Chairs for the learning centre','Two sturdy wooden chairs for our community classroom and learning centre.','Furniture',2,'Good','Kothrud, Pune',0),
            (3,'donation','Books to spark a little curiosity','Eight science textbooks and reference books for high school students.','Books',8,'Good','Hadapsar, Pune',0),
        ]
        for uid,kind,title,description,category,quantity,condition,location,ram in entries:
            insert_listing(c,ListingInput(kind=kind,title=title,description=description,category=category,quantity=quantity,condition=condition,location=location,available_from=start,available_to=end,ram_gb=ram,transport=True),uid)
        proposal=c.execute("INSERT INTO proposals(donation_id,request_id,quantity,donor_accepted,recipient_accepted,status) VALUES(4,8,2,1,1,'booked')").lastrowid
        c.execute('UPDATE listings SET remaining=remaining-2 WHERE id IN (4,8)')
        features=[5.3,3,2,1,4,48,1,0]
        c.execute('INSERT INTO bookings(proposal_id,donation_id,request_id,quantity,pickup_from,pickup_to,distance,transport,prediction,features,created_at,updated_at) VALUES(?,4,8,2,?,?,5.3,1,?,?,?,?)',(proposal,stamp(start),stamp(end),intelligence.predictor.predict(features),json.dumps(features),stamp(),stamp()))
        for uid in [1,2]:
            notify(c,uid,'Your first connection is ready','Two classroom chairs are reserved. Open deliveries to coordinate pickup.',1)
        notify(c,1,'Good things find their people','Your laptop, book, and clothing donations have nearby needs. Review suggested matches.')

def get_matches(uid=None):
    with db() as c:
        listings=[dict(r) for r in c.execute('SELECT l.*,u.name AS owner_name FROM listings l JOIN users u ON u.id=l.owner_id WHERE remaining>0 AND available_to>?',(stamp(),))]
        proposals={(r['donation_id'],r['request_id']):dict(r) for r in c.execute('SELECT * FROM proposals ORDER BY id')}
    result=matching_agent.invoke({'payload':{'donations':[l for l in listings if l['kind']=='donation'],'requests':[l for l in listings if l['kind']=='request']}})
    matches=[]
    for m in result['result']['matches']:
        d,r=m['donation'],m['request']
        if uid and uid not in [d['owner_id'],r['owner_id']]: continue
        proposal=proposals.get((d['id'],r['id']))
        if proposal and proposal['status'] in ['declined','booked']: continue
        for item in [d,r]: item.pop('embedding',None)
        m['proposal']=proposal
        matches.append(m)
    return matches,result['trace']

def run_reminders_once():
    # No paid route lookups in the background. Provider content is never cached.
    with db(True) as c:
        bookings=c.execute("SELECT b.*,d.owner_id donor,r.owner_id recipient FROM bookings b JOIN listings d ON d.id=b.donation_id JOIN listings r ON r.id=b.request_id WHERE b.status IN ('Confirmed','Picked up','Failed')").fetchall()
        for b in bookings:
            if parse(b['pickup_from'])-now()>timedelta(hours=24):continue
            overdue=now()>parse(b['pickup_to'])
            needs_review=overdue or (parse(b['pickup_from'])-now()<timedelta(hours=12) and (not b['donor_confirmed'] or not b['recipient_confirmed']))
            if needs_review:
                c.execute('UPDATE bookings SET manual_review=1 WHERE id=?',(b['id'],))
                for person in [b['donor'],b['recipient']]:
                    notify(c,person,'Manual coordination needed','Please review the deadline and availability. No automatic cancellation will occur. Before pickup, a person may cancel and release items for rematching.',b['id'],f"review:{b['id']}:{person}:{b['pickup_from']}")
            body='The agreed window has passed. Please coordinate a resolution.' if overdue else 'Your pickup is coming up. Check transport and confirm the handover.'
            for person in [b['donor'],b['recipient']]:
                notify(c,person,'Delivery needs attention' if overdue else 'A little pickup reminder',body,b['id'],f"reminder:{b['id']}:{person}:{b['pickup_from']}:{'overdue' if overdue else 'upcoming'}")

async def reminder_loop():
    while True:
        await asyncio.sleep(60)
        await asyncio.to_thread(run_reminders_once)

@asynccontextmanager
async def lifespan(app):
    init_db()
    intelligence.initialize_embeddings()
    seed()
    task=asyncio.create_task(reminder_loop())
    yield
    task.cancel()

app=FastAPI(title='Kindred Donation Coordination API',version='1.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5178','http://localhost:5178'],allow_methods=['GET','POST','PATCH'],allow_headers=['Content-Type','X-User-Id'])

@app.get('/api/health')
def health():
    import os
    return {'status':'ok','database':'SQLite','search':intelligence.search_mode,'orchestration':'LangGraph · 3 StateGraphs','agent_mode':'LLM assisted' if os.getenv('LLM_API_KEY') else 'Local deterministic tools','prediction':'Random Forest · synthetic demo training','authentication':'Local demo profiles; not production authentication','maps':maps_status(),'prediction_version':2}

@app.get('/api/bootstrap')
def bootstrap(uid:int=Actor):
    with db() as c:
        users=[dict(r) for r in c.execute('SELECT * FROM users')]
    return {'users':users,'locations':list(LOCATIONS),'current_user':uid,'system':health()}

@app.get('/api/listings')
def listings(uid:int=Actor):
    with db() as c:
        result=[dict(r) for r in c.execute('SELECT l.*,u.name AS owner_name FROM listings l JOIN users u ON u.id=l.owner_id WHERE owner_id=? ORDER BY id DESC',(uid,))]
    for r in result:r.pop('embedding',None)
    return result

@app.post('/api/listings',status_code=201)
def create_listing(data:ListingInput,uid:int=Actor):
    with db(True) as c:
        identity=insert_listing(c,data,uid)
        notify(c,uid,'Your '+('donation' if data.kind=='donation' else 'need')+' is live',f'{data.title} is ready for the Matching Agent.')
    return {'id':identity}

class IntakeInput(BaseModel):
    text:str=Field(min_length=12,max_length=2500)
@app.post('/api/agents/intake')
def intake(data:IntakeInput,uid:int=Actor):
    result=intake_agent.invoke({'payload':data.model_dump()})
    log_run('Intake',uid,result['trace'])
    return result

@app.get('/api/matches')
def matches(uid:int=Actor):
    result,trace=get_matches(uid)
    return {'matches':result,'trace':trace}

class ProposalInput(BaseModel):
    donation_id:int
    request_id:int
    quantity:int=Field(ge=1,le=10000)
    action:Literal['accept','decline']

@app.post('/api/proposals')
def decide_proposal(data:ProposalInput,uid:int=Actor):
    # Recheck semantic and eligibility rules on EVERY acceptance, not just the first.
    candidates,trace=get_matches(uid)
    eligible=next((m for m in candidates if m['donation']['id']==data.donation_id and m['request']['id']==data.request_id),None)
    if data.action=='accept' and eligible:
        route=checked_route(uid,eligible['donation'],eligible['request'],eligible['pickup_from'])
        if route['source'] in ['google_maps','osrm'] and route['distance_km']>min(eligible['donation']['max_distance'],eligible['request']['max_distance']):
            raise HTTPException(409,'The driving route exceeds the maximum travel distance chosen for these listings. Review your travel preferences.')
    else:route=None
    with db(True) as c:
        d=row(c.execute('SELECT * FROM listings WHERE id=?',(data.donation_id,)).fetchone())
        r=row(c.execute('SELECT * FROM listings WHERE id=?',(data.request_id,)).fetchone())
        if not d or not r or d['kind']!='donation' or r['kind']!='request': raise HTTPException(404,'Donation or request not found')
        if uid not in [d['owner_id'],r['owner_id']]:raise HTTPException(403,'Only the donor or recipient may respond')
        p=row(c.execute('SELECT * FROM proposals WHERE donation_id=? AND request_id=? ORDER BY id DESC LIMIT 1',(d['id'],r['id'])).fetchone())
        if p and p['status']=='booked':
            return {'booking_id':c.execute('SELECT id FROM bookings WHERE proposal_id=?',(p['id'],)).fetchone()[0],'message':'Already reserved'}
        if p and p['status']=='cancelled':
            p=None
        if p and p['status']!='pending':raise HTTPException(409,'This proposal has ended')
        if data.action=='accept' and (not eligible or min(d['available_to'],r['available_to'])<=stamp() or data.quantity>min(d['remaining'],r['remaining'])):raise HTTPException(409,'This match is no longer available or eligible')
        if p and p['quantity']!=data.quantity: raise HTTPException(409,'Accept the same quantity as the other party')
        if not p:
            pid=c.execute('INSERT INTO proposals(donation_id,request_id,quantity) VALUES(?,?,?)',(d['id'],r['id'],data.quantity)).lastrowid
        else:pid=p['id']
        if data.action=='decline':
            c.execute("UPDATE proposals SET status='declined' WHERE id=?",(pid,))
            return {'message':'Proposal declined'}
        field='donor_accepted' if uid==d['owner_id'] else 'recipient_accepted'
        c.execute(f'UPDATE proposals SET {field}=1 WHERE id=?',(pid,))
        p=dict(c.execute('SELECT * FROM proposals WHERE id=?',(pid,)).fetchone())
        other=r['owner_id'] if uid==d['owner_id'] else d['owner_id']
        if not(p['donor_accepted'] and p['recipient_accepted']):
            notify(c,other,'A match is waiting for you',f"Review {d['title']} and accept to reserve {p['quantity']} items.",key=f"proposal:{pid}:{other}")
            return {'message':'Accepted! Waiting for the other party. Switch demo profile to review their side.'}
        # BEGIN IMMEDIATE + conditional decrements cover competing proposal reservations.
        for identity in [d['id'],r['id']]:
            changed=c.execute('UPDATE listings SET remaining=remaining-? WHERE id=? AND remaining>=?',(p['quantity'],identity,p['quantity'])).rowcount
            if changed!=1:raise HTTPException(409,'Quantity has been reserved by another booking')
        start,end=eligible['pickup_from'],eligible['pickup_to']
        history=c.execute("SELECT count(*) FROM bookings b JOIN listings l ON b.donation_id=l.id WHERE b.status='Delivered' AND l.owner_id=?",(d['owner_id'],)).fetchone()[0]
        features=[eligible['distance'],intelligence.CATEGORIES.index(d['category']),p['quantity'],int(bool(d['transport'] or r['transport'])),(parse(end)-parse(start)).total_seconds()/3600,max(0,(parse(start)-now()).total_seconds()/3600),1,history]
        result=delivery_agent.invoke({'payload':{'features':features,'transport':bool(features[3]),'both_confirmed':True,'route':route,'local_tools_only':True}})
        bid=c.execute('INSERT INTO bookings(proposal_id,donation_id,request_id,quantity,pickup_from,pickup_to,distance,transport,prediction,features,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(pid,d['id'],r['id'],p['quantity'],start,end,eligible['distance'],features[3],result['result']['probability'],json.dumps(features),stamp(),stamp())).lastrowid
        c.execute('UPDATE bookings SET risk_level=?,risk_factors=?,last_assessed_at=?,last_features=?,assessment_version=2,prediction_basis=? WHERE id=?',(result['result']['risk_level'],json.dumps([r for r in result['result']['risk_factors'] if r['code'] not in ['traffic','travel_window']]),stamp(),json.dumps(features),prediction_basis(route),bid))
        c.execute("UPDATE proposals SET status='booked' WHERE id=?",(pid,))
        c.execute('INSERT INTO agent_runs(agent,user_id,trace,created_at) VALUES(?,?,?,?)',('Delivery',uid,json.dumps(result['trace']),stamp()))
        for person in [d['owner_id'],r['owner_id']]:notify(c,person,'It’s a match. Let’s make it happen.',f"{p['quantity']} items reserved. {result['result']['message']}",bid)
    return {'booking_id':bid,'message':'Both accepted. Items reserved and booking confirmed.'}

@app.get('/api/bookings')
def bookings(uid:int=Actor):
    with db() as c:
        result=[dict(r) for r in c.execute("""SELECT b.*,d.title,d.category,d.location pickup_location,r.location dropoff_location,
            d.owner_id donor_id,r.owner_id recipient_id,du.name donor_name,ru.name recipient_name
            FROM bookings b JOIN listings d ON b.donation_id=d.id JOIN listings r ON b.request_id=r.id
            JOIN users du ON du.id=d.owner_id JOIN users ru ON ru.id=r.owner_id
            WHERE d.owner_id=? OR r.owner_id=? ORDER BY b.id DESC""",(uid,uid))]
        for b in result:
            b['risk_details']=json.loads(b['risk_factors'])
            b['schedule_proposal']=row(c.execute("SELECT * FROM schedule_proposals WHERE booking_id=? AND status='pending'",(b['id'],)).fetchone())
            b['coordination_history']=[dict(e) for e in c.execute('SELECT e.*,u.name actor_name FROM coordination_events e LEFT JOIN users u ON u.id=e.actor_id WHERE booking_id=? ORDER BY e.id DESC LIMIT 12',(b['id'],))]
    return result

class BookingAction(BaseModel):
    action:Literal['pickup','deliver','cancel','fail','transport','coordinate','reschedule']
    note:str=Field(default='',max_length=1000)
    pickup_from:datetime|None=None
    pickup_to:datetime|None=None

@app.post('/api/bookings/{bid}/actions')
def booking_action(bid:int,data:BookingAction,uid:int=Actor):
    with db(True) as c:
        b=row(c.execute('SELECT b.*,d.owner_id donor_id,r.owner_id recipient_id FROM bookings b JOIN listings d ON d.id=b.donation_id JOIN listings r ON r.id=b.request_id WHERE b.id=?',(bid,)).fetchone())
        if not b:raise HTTPException(404,'Booking not found')
        if uid not in [b['donor_id'],b['recipient_id']]:raise HTTPException(403,'This booking belongs to another profile')
        status=b['status']
        terminal=status in ['Delivered','Cancelled']
        if terminal:raise HTTPException(409,'This booking has ended')
        new=status
        if data.action=='pickup':
            if uid!=b['donor_id'] or status!='Confirmed':raise HTTPException(409,'Only the donor can confirm handover of a confirmed booking')
            new='Picked up'
        elif data.action=='deliver':
            if uid!=b['recipient_id'] or status not in ['Picked up','Failed']:raise HTTPException(409,'Only the recipient can confirm receipt after pickup')
            new='Delivered'
            label=int(now()<=parse(b['pickup_to']))
            c.execute('UPDATE bookings SET label=?,completed_at=? WHERE id=?',(label,stamp(),bid))
        elif data.action=='cancel':
            if status!='Confirmed':raise HTTPException(409,'Cancellation releases stock only before pickup. Resolve problems after handover.')
            new='Cancelled'
            for lid in [b['donation_id'],b['request_id']]:c.execute('UPDATE listings SET remaining=remaining+? WHERE id=?',(b['quantity'],lid))
            c.execute('UPDATE bookings SET label=0 WHERE id=?',(bid,))
            c.execute("UPDATE proposals SET status='cancelled' WHERE id=?",(b['proposal_id'],))
        elif data.action=='fail':
            if status!='Picked up':raise HTTPException(409,'Flag a delivery issue after pickup; cancel before pickup instead')
            if not data.note.strip():raise HTTPException(422,'Describe the issue so both parties can resolve it')
            new='Failed'
            # Failed is unresolved, not a training label until outcome/deadline is known.
            c.execute('UPDATE bookings SET note=? WHERE id=?',(data.note,bid))
        elif data.action=='transport':
            if status!='Confirmed':raise HTTPException(409,'Arrange transport before pickup')
            raise HTTPException(422,'Choose donor delivers or recipient collects in the transport plan, then confirm responsibility.')
        elif data.action=='reschedule':
            if status!='Confirmed' or not data.pickup_from or not data.pickup_to:raise HTTPException(409,'Provide a new window before pickup')
            if data.pickup_from.tzinfo is None or data.pickup_to.tzinfo is None or data.pickup_from<=now() or data.pickup_to<=data.pickup_from:raise HTTPException(422,'Provide a future pickup window with timezone')
            # Rescheduling is a proposal; the other party must explicitly confirm via coordination.
            raise HTTPException(409,'Post a coordination note to agree a new time with the other party; this demo preserves the mutually accepted window.')
        c.execute('UPDATE bookings SET status=?,updated_at=?,assessment_version=assessment_version+1 WHERE id=?',(new,stamp(),bid))
        if new in ['Cancelled','Picked up','Delivered','Failed']:c.execute("UPDATE schedule_proposals SET status='expired' WHERE booking_id=? AND status='pending'",(bid,))
        message=f'Booking #{bid:04d}: {new}.'
        if data.action=='coordinate':
            if not data.note.strip():raise HTTPException(422,'Enter a coordination message')
            message=data.note.strip()
        if data.action in ['coordinate','transport']:
            current=dict(c.execute('SELECT * FROM bookings WHERE id=?',(bid,)).fetchone())
            message+=' Use Reassess delivery to refresh the risk estimate.'
        for person in [b['donor_id'],b['recipient_id']]:notify(c,person,'Delivery update',message,bid)
    return {'message':message,'status':new}


def load_booking(c,bid,uid):
    b=row(c.execute("""SELECT b.*,d.owner_id donor_id,r.owner_id recipient_id,d.category,
        d.lat origin_lat,d.lon origin_lon,r.lat destination_lat,r.lon destination_lon
        FROM bookings b JOIN listings d ON d.id=b.donation_id JOIN listings r ON r.id=b.request_id WHERE b.id=?""",(bid,)).fetchone())
    if not b:raise HTTPException(404,'Booking not found')
    if uid not in [b['donor_id'],b['recipient_id']]:raise HTTPException(403,'This booking belongs to another profile')
    return b

def prediction_basis(route):
    if route and route['source']=='osrm':return 'OSRM road distance and estimated travel time; live traffic unknown'
    return 'Google Maps route at inference' if route and route['source']=='google_maps' else 'Simulated traffic demo' if route and route['source']=='simulated' else 'Independent planning inputs; traffic unknown'

def current_features(b):
    original=json.loads(b['features'])
    return [b['distance'],intelligence.CATEGORIES.index(b['category']),b['quantity'],int(b['transport']),
        (parse(b['pickup_to'])-parse(b['pickup_from'])).total_seconds()/3600,
        max(0,(parse(b['pickup_from'])-now()).total_seconds()/3600),
        int(bool(b['donor_confirmed'] and b['recipient_confirmed'])),original[7]]

def assess(b,route=None):
    return delivery_agent.invoke({'payload':{
        'features':current_features(b),'transport':bool(b['transport']),
        'transport_responsibility':b['transport_responsibility'],'vehicle_capacity':b['vehicle_capacity'],
        'both_confirmed':bool(b['donor_confirmed'] and b['recipient_confirmed']),
        'overdue':now()>parse(b['pickup_to']),'route':route,'local_tools_only':True}})

def save_assessment(c,b,result,uid):
    value=result['result']
    # Do not persist provider content or route-derived features for later model training.
    risks=[r for r in value['risk_factors'] if r['code'] not in ['traffic','travel_window']]
    c.execute('UPDATE bookings SET prediction=?,risk_level=?,risk_factors=?,last_assessed_at=?,last_features=?,prediction_basis=? WHERE id=?',
        (value['probability'],value['risk_level'],json.dumps(risks),stamp(),json.dumps(current_features(b)),value.get('prediction_basis','Independent planning inputs; traffic unknown'),b['id']))
    c.execute('INSERT INTO agent_runs(agent,user_id,trace,created_at) VALUES(?,?,?,?)',('Delivery',uid,json.dumps(result['trace']),stamp()))
    if value['probability']<.65 or risks:
        for person in [b['donor_id'],b['recipient_id']]:
            notify(c,person,'Your delivery could use a check-in',('Review: '+ '; '.join(r['title'] for r in risks[:3])+'. Your booking stays active; no automatic cancellation.') if risks else 'A low advisory score needs a human check-in. Your booking stays active.',b['id'],f"risk:{b['id']}:{person}:{b['assessment_version']}")

class RoutePreview(BaseModel):
    donation_id:int
    request_id:int
    simulate:bool=False

@app.post('/api/routes/preview')
def preview_match_route(data:RoutePreview,uid:int=Actor):
    with db() as c:
        d=row(c.execute("SELECT * FROM listings WHERE id=? AND kind='donation'",(data.donation_id,)).fetchone())
        r=row(c.execute("SELECT * FROM listings WHERE id=? AND kind='request'",(data.request_id,)).fetchone())
    if not d or not r:raise HTTPException(404,'Listing not found')
    if uid not in [d['owner_id'],r['owner_id']]:raise HTTPException(403,'Only a listing owner can preview this route')
    route=checked_route(uid,d,r,max(d['available_from'],r['available_from']),simulate=data.simulate)
    return {'route':route,'within_distance_preference':route['distance_km']<=min(d['max_distance'],r['max_distance'])}

class CoordinationInput(BaseModel):
    action:Literal['plan_transport','confirm_availability','request_confirmation','propose_window','accept_window','decline_window','reassess']
    responsibility:Literal['donor_delivers','recipient_collects']|None=None
    driver_name:str=Field(default='',max_length=100)
    vehicle_type:str=Field(default='',max_length=100)
    vehicle_capacity:int=Field(default=0,ge=0,le=10000)
    pickup_from:datetime|None=None
    pickup_to:datetime|None=None
    proposal_id:int|None=None
    include_traffic:bool=False
    simulate_traffic:bool=False

@app.post('/api/bookings/{bid}/coordination')
def coordinate_booking(bid:int,data:CoordinationInput,uid:int=Actor):
    # External calls run before acquiring SQLite's inventory write lock.
    with db() as c:before=load_booking(c,bid,uid)
    if before['status'] not in ['Confirmed','Picked up','Failed']:raise HTTPException(409,'This booking has ended')
    route=None
    if data.action=='reassess' and data.include_traffic:
        route=checked_route(uid,{'lat':before['origin_lat'],'lon':before['origin_lon']},{'lat':before['destination_lat'],'lon':before['destination_lon']},before['pickup_from'],simulate=data.simulate_traffic)
    message='Delivery risk reassessed. This score is advisory.'
    with db(True) as c:
        b=load_booking(c,bid,uid)
        if b['assessment_version']!=before['assessment_version'] or b['status']!=before['status']:raise HTTPException(409,'Booking changed while assessing. Please retry with the latest details.')
        if data.action!='reassess' and b['status']!='Confirmed':raise HTTPException(409,'Change pickup arrangements only before handover')
        if data.action=='plan_transport':
            if not data.responsibility:raise HTTPException(422,'Choose who is responsible for transport')
            responsible=b['donor_id'] if data.responsibility=='donor_delivers' else b['recipient_id']
            if uid!=responsible:raise HTTPException(403,'Only the responsible party may confirm their own transport commitment')
            c.execute('UPDATE bookings SET transport=1,transport_responsibility=?,driver_name=?,vehicle_type=?,vehicle_capacity=?,transport_verified_by=? WHERE id=?',
                (data.responsibility,data.driver_name.strip(),data.vehicle_type.strip(),data.vehicle_capacity,uid,bid))
            message='Transport responsibility confirmed by the responsible party. Vehicle details are self-reported.'
        elif data.action=='confirm_availability':
            field='donor_confirmed' if uid==b['donor_id'] else 'recipient_confirmed'
            c.execute(f'UPDATE bookings SET {field}=1 WHERE id=?',(bid,))
            message='Your availability for the agreed window is confirmed.'
        elif data.action=='request_confirmation':
            other='recipient_confirmed' if uid==b['donor_id'] else 'donor_confirmed'
            c.execute(f'UPDATE bookings SET {other}=0 WHERE id=?',(bid,))
            message='The other party has been asked to reconfirm availability. Their previous acceptance remains recorded.'
        elif data.action=='propose_window':
            start,end=data.pickup_from,data.pickup_to
            if not start or not end or start.tzinfo is None or end.tzinfo is None or start<=now() or end<=start:raise HTTPException(422,'Choose a future pickup window with timezone and end after start')
            c.execute("UPDATE schedule_proposals SET status='superseded' WHERE booking_id=? AND status='pending'",(bid,))
            c.execute('INSERT INTO schedule_proposals(booking_id,proposed_by,pickup_from,pickup_to,created_at) VALUES(?,?,?,?,?)',(bid,uid,stamp(start),stamp(end),stamp()))
            message='New window proposed. The existing agreed window stays in effect until the other party accepts.'
        elif data.action in ['accept_window','decline_window']:
            proposal=row(c.execute("SELECT * FROM schedule_proposals WHERE id=? AND booking_id=? AND status='pending'",(data.proposal_id,bid)).fetchone())
            if not proposal:raise HTTPException(409,'This proposal is no longer pending')
            if proposal['proposed_by']==uid:raise HTTPException(403,'The other party must respond to your proposal')
            if data.action=='accept_window':
                if parse(proposal['pickup_from'])<=now():raise HTTPException(409,'The proposed window is in the past. Propose a new one.')
                c.execute('UPDATE bookings SET pickup_from=?,pickup_to=?,donor_confirmed=1,recipient_confirmed=1,manual_review=0 WHERE id=?',(proposal['pickup_from'],proposal['pickup_to'],bid))
                c.execute("UPDATE schedule_proposals SET status='accepted' WHERE id=?",(proposal['id'],))
                message='Both parties agreed to the new pickup window. The prediction has been refreshed.'
            else:
                c.execute("UPDATE schedule_proposals SET status='declined' WHERE id=?",(proposal['id'],))
                message='Proposed window declined. The existing agreed window is unchanged.'
        c.execute('UPDATE bookings SET assessment_version=assessment_version+1,updated_at=? WHERE id=?',(stamp(),bid))
        current=load_booking(c,bid,uid)
        if current['donor_confirmed'] and current['recipient_confirmed'] and now()<=parse(current['pickup_to']):
            c.execute('UPDATE bookings SET manual_review=0 WHERE id=?',(bid,))
        result=assess(current,route)
        result['result']['prediction_basis']=prediction_basis(route)
        save_assessment(c,current,result,uid)
        # Event history intentionally contains no provider route data, driver PII, or raw features.
        c.execute('INSERT INTO coordination_events(booking_id,actor_id,action,details,created_at) VALUES(?,?,?,?,?)',(bid,uid,data.action,message,stamp()))
        if data.action!='reassess':
            for person in [b['donor_id'],b['recipient_id']]:notify(c,person,'Delivery coordination update',message,bid)
    return {'message':message,'assessment':result['result'],'route':route}

@app.get('/api/notifications')
def notifications(uid:int=Actor):
    with db() as c:return [dict(r) for r in c.execute('SELECT * FROM notifications WHERE user_id=? ORDER BY id DESC LIMIT 100',(uid,))]

@app.post('/api/notifications/read')
def read_notifications(uid:int=Actor):
    with db(True) as c:c.execute('UPDATE notifications SET read=1 WHERE user_id=?',(uid,))
    return {'message':'All caught up'}

@app.get('/api/agents')
def agent_status(uid:int=Actor):
    with db() as c:runs=[dict(r) for r in c.execute('SELECT * FROM agent_runs WHERE user_id=? ORDER BY id DESC LIMIT 20',(uid,))]
    return {'system':health(),'runs':runs,'graphs':{
        'Intake':intake_agent.get_graph().draw_mermaid(),
        'Matching':matching_agent.get_graph().draw_mermaid(),
        'Delivery':delivery_agent.get_graph().draw_mermaid()}}
