"""On-demand Routes API previews. Never persist or cache Google's route content.
The RF consumes transient traffic features at inference only; training is synthetic.
"""
import os
import math
import time
from collections import OrderedDict
from threading import Lock
from datetime import datetime, timezone
from urllib.parse import urlencode
import httpx
from .intelligence import distance_km

ROUTES_URL='https://routes.googleapis.com/directions/v2:computeRoutes'
OSRM_URL='https://router.project-osrm.org/route/v1/driving'
_osrm_cache=OrderedDict()
_osrm_lock=Lock()
_osrm_last_request=None
OSRM_CACHE_SECONDS=900


def osrm_metrics(origin,destination,result):
    global _osrm_last_request
    key=(round(origin['lon'],6),round(origin['lat'],6),round(destination['lon'],6),round(destination['lat'],6))
    with _osrm_lock:
        instant=time.monotonic()
        cached=_osrm_cache.get(key)
        if cached and instant-cached[0]<OSRM_CACHE_SECONDS:
            _osrm_cache.move_to_end(key)
            return {**result,**cached[1],'cache_hit':True}
        if _osrm_last_request is not None and instant-_osrm_last_request<1:
            return {**result,'source':'unavailable','note':'The public OSRM demo is limited to one request per second. Please retry shortly. No traffic estimate is available.'}
        _osrm_last_request=instant
        coords=f"{origin['lon']},{origin['lat']};{destination['lon']},{destination['lat']}"
        try:
            response=httpx.get(f'{OSRM_URL}/{coords}',params={'overview':'false','steps':'false','alternatives':'false'},
                headers={'User-Agent':'KindredDonationDemo/1.0 (local donation coordination demo)'},timeout=httpx.Timeout(8,connect=3))
            response.raise_for_status()
            body=response.json()
            if body.get('code')!='Ok' or not body.get('routes'):
                return {**result,'source':'unavailable','note':'OSRM could not find a drivable route between these neighbourhoods. Coordinate the route manually.'}
            route=body['routes'][0];road=float(route['distance'])/1000;duration=float(route['duration'])/60
            if not all(math.isfinite(x) and x>=0 for x in [road,duration]):raise ValueError('Invalid route metrics')
            values={'source':'osrm','distance_km':round(road,1),'duration_minutes':round(duration,1),'static_duration_minutes':round(duration,1),
                'delay_minutes':None,'traffic_available':False,'route_fetched_at':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                'note':'OSRM road-route estimate using OpenStreetMap. Travel time uses routing speeds, not live traffic or a forecast for the selected departure. Loading and travel to the donor are additional.',
                'attribution':'Routing: OSRM · Map data: © OpenStreetMap contributors (ODbL)',
                'navigation_url':'https://www.openstreetmap.org/directions?'+urlencode({'engine':'fossgis_osrm_car','route':f"{origin['lat']},{origin['lon']};{destination['lat']},{destination['lon']}"}),
                'navigation_label':'Open in OpenStreetMap'}
            _osrm_cache[key]=(instant,values)
            _osrm_cache.move_to_end(key)
            while len(_osrm_cache)>256:_osrm_cache.popitem(last=False)
            return {**result,**values,'cache_hit':False}
        except (httpx.HTTPError,ValueError,KeyError,TypeError,IndexError,AttributeError):
            return {**result,'source':'unavailable','note':'The free OSRM demo service is unavailable. Straight-line distance is shown; road travel time and traffic are unknown. Try again later or use the labelled simulation.'}


def maps_status():
    mode=os.getenv('MAPS_MODE','osrm')
    if mode=='osrm':return 'OSRM / OpenStreetMap · no key · no live traffic'
    if mode=='demo':return 'Simulated traffic demo (not Google Maps)'
    if mode=='off':return 'Disabled · straight-line distance only'
    return 'Google Maps Routes API configured' if os.getenv('GOOGLE_MAPS_API_KEY') else 'Not configured · straight-line distance only'

def route_metrics(origin,destination,departure,simulate=False):
    direct=distance_km(origin,destination)
    now=datetime.now(timezone.utc)
    planned=datetime.fromisoformat(departure.replace('Z','+00:00'))
    when=max(planned,now).strftime('%Y-%m-%dT%H:%M:%SZ')
    result={'source':'straight_line','distance_km':direct,'straight_line_km':direct,
        'duration_minutes':None,'static_duration_minutes':None,'delay_minutes':None,
        'departure_time':when,'requested_departure_time':departure,'departure_adjusted':planned<now,
        'checked_at':now.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'note':'Traffic is unavailable. Distance is straight-line between approximate neighbourhood centres.',
        'maps_url':'https://www.google.com/maps/dir/?'+urlencode({'api':1,'origin':f"{origin['lat']},{origin['lon']}",'destination':f"{destination['lat']},{destination['lon']}",'travelmode':'driving'}),
        'location_precision':'Approximate neighbourhood centres; not exact pickup addresses.'}
    mode=os.getenv('MAPS_MODE','osrm')
    if mode=='demo' or simulate:
        road=round(direct*1.35,1);static=max(5,round(road/30*60));delay=round(static*.6)
        return {**result,'source':'simulated','distance_km':road,'static_duration_minutes':static,'duration_minutes':static+delay,'delay_minutes':delay,'note':'Simulated traffic for testing. These numbers are not supplied by Google Maps.'}
    if mode=='osrm':return osrm_metrics(origin,destination,result)
    key=os.getenv('GOOGLE_MAPS_API_KEY')
    if mode=='off' or not key:return result
    def waypoint(p):return {'location':{'latLng':{'latitude':p['lat'],'longitude':p['lon']}}}
    try:
        response=httpx.post(ROUTES_URL,
            headers={'X-Goog-Api-Key':key,'X-Goog-FieldMask':'routes.distanceMeters,routes.duration,routes.staticDuration','Content-Type':'application/json'},
            json={'origin':waypoint(origin),'destination':waypoint(destination),'travelMode':'DRIVE','routingPreference':'TRAFFIC_AWARE_OPTIMAL','trafficModel':'BEST_GUESS','departureTime':when,'computeAlternativeRoutes':False},timeout=httpx.Timeout(8,connect=3))
        response.raise_for_status()
        routes=response.json().get('routes',[])
        if not routes:return {**result,'source':'unavailable','note':'Google Maps returned no driving route. Coordinate manually; no delivery was cancelled.'}
        route=routes[0];duration=float(route['duration'].removesuffix('s'))/60;static=float(route['staticDuration'].removesuffix('s'))/60;road=float(route['distanceMeters'])/1000
        if min(duration,static,road)<0 or not all(math.isfinite(x) for x in [duration,static,road]):raise ValueError('Invalid route metrics')
        return {**result,'source':'google_maps','distance_km':round(road,1),'duration_minutes':round(duration,1),'static_duration_minutes':round(static,1),'delay_minutes':round(max(0,duration-static),1),'note':'Google Maps traffic-aware estimate for the departure time shown. Future departures use forecast traffic. Loading and travel to the donor are additional.'}
    except (httpx.HTTPError,ValueError,KeyError,TypeError,IndexError,AttributeError):
        return {**result,'source':'unavailable','note':'Google Maps is unavailable or its key/API configuration needs attention. Straight-line distance is shown; traffic is unknown.'}
