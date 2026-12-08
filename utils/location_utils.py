"""
location_utils.py - Geospatial and Interactive Map Utilities
=============================================================
Distance calculations using the Haversine formula, Indian city coordinates,
and interactive Folium map visualization integrated with Streamlit.
"""

import math
import html
from typing import List, Dict, Optional, Tuple, Any
import folium
from folium import plugins
from streamlit_folium import st_folium
import streamlit as st

# Earth's radius in kilometers
EARTH_RADIUS_KM = 6371.0

# Geographic centers for major Indian metropolitan hubs
CITY_CENTERS: Dict[str, Tuple[float, float]] = {
    "bangalore": (12.9716, 77.5946),
    "bengaluru": (12.9716, 77.5946),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "new delhi": (28.6139, 77.2090),
    "chennai": (13.0827, 80.2707),
    "hyderabad": (17.3850, 78.4867),
    "pune": (18.5204, 73.8567),
    "kolkata": (22.5726, 88.3639),
    "jaipur": (26.9124, 75.7873),
    "ahmedabad": (23.0225, 72.5714),
    "surat": (21.1702, 72.8311),
    "lucknow": (26.8467, 80.9462),
    "coimbatore": (11.0168, 76.9558),
    "indore": (22.7196, 75.8577),
    "nagpur": (21.1458, 79.0882),
    "mysore": (12.2958, 76.6394),
    "mysuru": (12.2958, 76.6394),
    "kanpur": (26.4499, 80.3319),
    "bhopal": (23.2599, 77.4126),
    "visakhapatnam": (17.6868, 83.2185),
    "vadodara": (22.3072, 73.1812),
    "chandigarh": (30.7333, 76.7794),
}

# Neighborhood / area coordinates per city for accurate Google-Maps-style distance calculation
AREA_COORDINATES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "Bangalore": {
        "City Center (MG Road)": (12.9752, 77.6066),
        "Indiranagar": (12.9784, 77.6408),
        "Koramangala": (12.9352, 77.6245),
        "HSR Layout": (12.9116, 77.6389),
        "Jayanagar": (12.9293, 77.5831),
        "Basavanagudi": (12.9450, 77.5714),
        "Whitefield": (12.9698, 77.7183),
        "Frazer Town": (12.9916, 77.6142),
        "Old Airport Road": (12.9602, 77.6485),
        "Bannerghatta Road": (12.8953, 77.5986),
        "Lavelle Road": (12.9712, 77.5985),
    },
    "Mumbai": {
        "Bandra West": (19.0601, 72.8305),
        "Fort / Colaba": (18.9298, 72.8331),
        "Juhu": (19.1025, 72.8260),
        "Andheri West": (19.1360, 72.8280),
        "Lower Parel": (19.0015, 72.8252),
        "Dadar West": (19.0225, 72.8428),
        "Khar West": (19.0702, 72.8365),
        "Tardeo": (18.9693, 72.8136),
        "Marine Lines": (18.9438, 72.8266),
    },
    "Delhi": {
        "Connaught Place": (28.6328, 77.2197),
        "Khan Market": (28.6003, 77.2273),
        "Hauz Khas": (28.5539, 77.1945),
        "Saket": (28.5280, 77.2150),
        "Vasant Kunj": (28.5350, 77.1540),
        "South Extension": (28.5684, 77.2216),
        "Lajpat Nagar": (28.5691, 77.2423),
        "Rajouri Garden": (28.6473, 77.1215),
        "Chandni Chowk": (28.6499, 77.2336),
    },
    "Hyderabad": {
        "Banjara Hills": (17.4280, 78.4408),
        "Jubilee Hills": (17.4320, 78.4065),
        "Madhapur": (17.4486, 78.3908),
        "Gachibowli": (17.4401, 78.3489),
        "Somajiguda": (17.4243, 78.4589),
        "Secunderabad": (17.4418, 78.4876),
        "RTC X Roads": (17.4082, 78.4983),
    },
    "Chennai": {
        "T Nagar": (13.0430, 80.2400),
        "Mylapore": (13.0335, 80.2642),
        "Royapettah": (13.0566, 80.2587),
        "Anna Nagar": (13.0852, 80.2104),
        "Velachery": (12.9782, 80.2184),
        "Greams Road": (13.0632, 80.2518),
        "Egmore": (13.0731, 80.2422),
    },
    "Pune": {
        "FC Road / Deccan": (18.5204, 73.8418),
        "Koregaon Park": (18.5365, 73.8930),
        "Camp": (18.5141, 73.8797),
        "Kalyani Nagar": (18.5463, 73.9032),
        "Kothrud": (18.5074, 73.8077),
        "Sassoon Road": (18.5312, 73.8765),
    },
    "Kolkata": {
        "Park Street": (22.5525, 88.3530),
        "Gariahat": (22.5186, 88.3653),
        "Salt Lake": (22.5802, 88.4026),
        "Alipore": (22.5358, 88.3308),
        "Esplanade": (22.5645, 88.3518),
        "Park Circus / Southern Ave": (22.5138, 88.3562),
    },
    "Jaipur": {
        "C-Scheme": (26.9085, 75.8012),
        "Civil Lines": (26.9092, 75.7865),
        "MI Road": (26.9189, 75.8115),
        "Vaishali Nagar": (26.9015, 75.7428),
        "Malviya Nagar": (26.8542, 75.8243),
        "Johari Bazar": (26.9182, 75.8266),
        "Raja Park": (26.8921, 75.8284),
    },
}

# Category icon colors and FontAwesome icon mappings
CATEGORY_STYLE_MAP: Dict[str, Dict[str, str]] = {
    "restaurants": {"color": "red", "icon": "cutlery"},
    "cafes": {"color": "orange", "icon": "coffee"},
    "gyms": {"color": "blue", "icon": "heartbeat"},
    "hotels": {"color": "green", "icon": "bed"},
    "salons": {"color": "purple", "icon": "scissors"},
    "hospitals": {"color": "darkred", "icon": "plus-square"},
    "pharmacies": {"color": "darkred", "icon": "medkit"},
    "supermarkets": {"color": "cadetblue", "icon": "shopping-cart"},
    "electronics": {"color": "darkblue", "icon": "laptop"},
    "clothing": {"color": "cadetblue", "icon": "tag"},
    "bookstores": {"color": "beige", "icon": "book"},
    "bakeries": {"color": "pink", "icon": "birthday-cake"},
    "opticals": {"color": "purple", "icon": "eye"},
    "cinemas": {"color": "darkpurple", "icon": "film"},
    "banks": {"color": "gray", "icon": "university"},
    "petrol stations": {"color": "black", "icon": "tint"},
}


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points on Earth using the Haversine formula.

    Formula:
        a = sin²(Δlat/2) + cos(lat1) * cos(lat2) * sin²(Δlon/2)
        c = 2 * atan2(√a, √(1−a))
        d = R * c

    Args:
        lat1: Latitude of point 1 in degrees.
        lon1: Longitude of point 1 in degrees.
        lat2: Latitude of point 2 in degrees.
        lon2: Longitude of point 2 in degrees.

    Returns:
        float: Distance between points in kilometers, rounded to 2 decimal places.
    """
    try:
        phi1 = math.radians(float(lat1))
        phi2 = math.radians(float(lat2))
        delta_phi = math.radians(float(lat2) - float(lat1))
        delta_lambda = math.radians(float(lon2) - float(lon1))
    except (ValueError, TypeError):
        return 0.0

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2)
    )
    # Numerical safeguard against precision drift
    a = min(1.0, max(0.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    distance = EARTH_RADIUS_KM * c

    return round(distance, 2)


def get_city_center(city: str) -> Tuple[float, float]:
    """
    Return the (latitude, longitude) center coordinates for major Indian cities.
    Returns Bangalore coordinates (12.9716, 77.5946) as fallback if city is unknown.

    Args:
        city: City name string.

    Returns:
        tuple: (latitude, longitude)
    """
    default_center = (12.9716, 77.5946)

    if not city or not isinstance(city, str):
        return default_center

    cleaned_city = city.strip().lower()
    return CITY_CENTERS.get(cleaned_city, default_center)


def get_city_areas(city: Optional[str]) -> List[str]:
    """Return known reference neighborhoods/areas for a given city."""
    if not city:
        return []
    for key, areas in AREA_COORDINATES.items():
        if key.lower() == city.strip().lower():
            return list(areas.keys())
    return []


def get_reference_coordinates(
    city: Optional[str] = None,
    area: Optional[str] = None,
) -> Optional[Tuple[float, float]]:
    """
    Resolve reference (latitude, longitude) from city and optional area name.
    Returns None if neither city nor area is supplied.
    """
    if area:
        area_l = area.strip().lower()
        for c_name, area_map in AREA_COORDINATES.items():
            if city and c_name.lower() != city.strip().lower():
                continue
            for a_name, coords in area_map.items():
                if area_l == a_name.lower() or area_l in a_name.lower() or a_name.lower() in area_l:
                    return coords
    if city:
        return get_city_center(city)
    return None


def create_business_map(
    businesses: List[Dict[str, Any]],
    center_lat: float = 20.5937,
    center_lon: float = 78.9629,
    zoom: int = 5,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
    user_label: str = "Your Location",
) -> folium.Map:
    """
    Create an interactive Folium map populated with business location markers
    and an optional user reference pin.
    """
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    if user_lat is not None and user_lon is not None:
        try:
            folium.Marker(
                location=[float(user_lat), float(user_lon)],
                popup=folium.Popup(f"<b>📍 {html.escape(user_label)}</b>", max_width=220),
                tooltip=f"📍 {user_label}",
                icon=folium.Icon(color="darkblue", icon="crosshairs", prefix="fa"),
            ).add_to(m)
        except (ValueError, TypeError):
            pass

    marker_cluster = plugins.MarkerCluster().add_to(m)

    for b in businesses:
        lat = b.get("latitude")
        lon = b.get("longitude")

        if lat is None or lon is None:
            continue

        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (ValueError, TypeError):
            continue

        name = b.get("name", "Business")
        category = b.get("category", "Establishment")
        rating = b.get("rating", 0.0)
        review_count = b.get("review_count", 0)
        price_range = b.get("price_range", "N/A")
        address = b.get("address", "")
        city = b.get("city", "")
        distance_km = b.get("distance_km")
        dist_html = (
            f'<div style="font-size: 12px; color: #047857; margin-bottom: 4px;">'
            f'📏 <strong>{float(distance_km):.2f} km away</strong></div>'
            if distance_km is not None
            else ""
        )

        cat_lower = category.strip().lower() if category else ""
        style_info = CATEGORY_STYLE_MAP.get(
            cat_lower, {"color": "blue", "icon": "info-sign"}
        )
        marker_color = style_info["color"]
        marker_icon = style_info["icon"]

        popup_html = f"""
        <div style="font-family: Arial, sans-serif; min-width: 180px; max-width: 260px;">
            <h4 style="margin: 0 0 5px 0; color: #1E3A8A; font-size: 14px;">{html.escape(name)}</h4>
            <div style="font-size: 11px; margin-bottom: 4px;">
                <span style="background-color: #E2E8F0; padding: 2px 6px; border-radius: 4px; font-weight: 600;">
                    {html.escape(category)}
                </span>
            </div>
            <div style="font-size: 12px; margin: 4px 0;">
                ⭐ <strong>{rating:.1f}</strong>/5.0 ({review_count:,} reviews)
            </div>
            {dist_html}
            <div style="font-size: 12px; color: #4B5563; margin-bottom: 4px;">
                💰 <strong>Price:</strong> {html.escape(str(price_range))}
            </div>
            {f'<div style="font-size: 11px; color: #6B7280;">📍 {html.escape(str(address or city))}</div>' if address or city else ''}
        </div>
        """

        tooltip_dist = f" · {float(distance_km):.1f} km" if distance_km is not None else ""
        folium.Marker(
            location=[lat_f, lon_f],
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{name} ({rating:.1f} ⭐{tooltip_dist})",
            icon=folium.Icon(color=marker_color, icon=marker_icon, prefix="fa"),
        ).add_to(marker_cluster)

    return m


def display_map_in_streamlit(
    businesses: List[Dict[str, Any]],
    center_city: Optional[str] = None,
    height: int = 500,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
    user_label: str = "Your Location",
):
    """
    Prepare and render an interactive Folium map inside Streamlit.
    Automatically filters out businesses without valid coordinates and adjusts center/zoom.
    """
    valid_businesses = []
    for b in businesses:
        lat = b.get("latitude")
        lon = b.get("longitude")
        if lat is not None and lon is not None:
            try:
                float(lat)
                float(lon)
                valid_businesses.append(b)
            except (ValueError, TypeError):
                continue

    if user_lat is not None and user_lon is not None:
        center_lat, center_lon = float(user_lat), float(user_lon)
        zoom = 12
    elif center_city:
        center_lat, center_lon = get_city_center(center_city)
        zoom = 12
    elif valid_businesses:
        center_lat = sum(float(b["latitude"]) for b in valid_businesses) / len(valid_businesses)
        center_lon = sum(float(b["longitude"]) for b in valid_businesses) / len(valid_businesses)
        zoom = 12 if len(valid_businesses) <= 10 else 10
    else:
        center_lat = 20.5937
        center_lon = 78.9629
        zoom = 5

    if not valid_businesses:
        st.info("📍 No geographic coordinates are available for the selected businesses.")

    m = create_business_map(
        businesses=valid_businesses,
        center_lat=center_lat,
        center_lon=center_lon,
        zoom=zoom,
        user_lat=user_lat,
        user_lon=user_lon,
        user_label=user_label,
    )

    st_folium(m, height=height, width=None, returned_objects=[])


def filter_by_distance(
    businesses: List[Dict[str, Any]],
    center_lat: float,
    center_lon: float,
    max_distance_km: float,
) -> List[Dict[str, Any]]:
    """
    Filter businesses located within max_distance_km from the specified coordinate.
    Businesses without valid coordinates are omitted.

    Args:
        businesses: List of business dictionaries.
        center_lat: Reference center latitude.
        center_lon: Reference center longitude.
        max_distance_km: Maximum radial distance in kilometers.

    Returns:
        list: Filtered list of businesses with 'distance_km' attribute attached.
    """
    filtered = []
    for b in businesses:
        lat = b.get("latitude")
        lon = b.get("longitude")
        if lat is None or lon is None:
            continue

        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (ValueError, TypeError):
            continue

        dist = haversine_distance(center_lat, center_lon, lat_f, lon_f)
        if dist <= max_distance_km:
            b_copy = b.copy()
            b_copy["distance_km"] = dist
            filtered.append(b_copy)

    return filtered


def get_nearest_businesses(
    businesses: List[Dict[str, Any]],
    lat: float,
    lon: float,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """
    Sort businesses by distance from reference coordinates and return top N nearest.

    Args:
        businesses: List of business dictionaries.
        lat: Latitude of origin point.
        lon: Longitude of origin point.
        top_n: Maximum number of nearest businesses to return.

    Returns:
        list: Top N nearest businesses sorted ascending by 'distance_km'.
    """
    with_distance = []
    for b in businesses:
        b_lat = b.get("latitude")
        b_lon = b.get("longitude")
        if b_lat is None or b_lon is None:
            continue

        try:
            lat_f = float(b_lat)
            lon_f = float(b_lon)
        except (ValueError, TypeError):
            continue

        dist = haversine_distance(lat, lon, lat_f, lon_f)
        b_copy = b.copy()
        b_copy["distance_km"] = dist
        with_distance.append(b_copy)

    with_distance.sort(key=lambda x: x["distance_km"])
    return with_distance[:top_n]
