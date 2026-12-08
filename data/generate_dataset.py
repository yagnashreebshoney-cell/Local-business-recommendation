"""
generate_dataset.py - Build a larger LocalLens dataset OFFLINE (no internet needed)
====================================================================================
Run from the project root:

    python generate_dataset.py

Reads  data/businesses.csv and data/reviews.csv (your original 60 / 150 rows),
keeps them untouched (ids 1-60) and APPENDS generated businesses + reviews.
Backups of both files are saved first.

IMPORTANT (say this in your report):
  * City names, locality names and approximate coordinates are real.
  * Business NAMES, addresses, ratings, review counts, prices, facilities and
    review texts are SYNTHETIC (generated), created for demonstration/testing.
"""
import os, csv, random, shutil
from datetime import datetime, timedelta

random.seed(2026)
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
BIZ_CSV, REV_CSV = os.path.join(DATA, "businesses.csv"), os.path.join(DATA, "reviews.csv")
PER_CITY_CATEGORY = 8
REVIEWS_PER_BUSINESS = (4, 6)

# City -> {locality: (lat, lon)}  (approximate locality centres)
CITIES = {
 "Bangalore": {"Koramangala": (12.9352,77.6245), "Indiranagar": (12.9719,77.6412), "Jayanagar": (12.9308,77.5838),
   "Whitefield": (12.9698,77.7500), "HSR Layout": (12.9116,77.6389), "MG Road": (12.9756,77.6068),
   "Malleshwaram": (13.0035,77.5646), "Electronic City": (12.8452,77.6602), "Hebbal": (13.0358,77.5970), "BTM Layout": (12.9166,77.6101)},
 "Mumbai": {"Bandra West": (19.0596,72.8295), "Andheri West": (19.1364,72.8296), "Powai": (19.1176,72.9060),
   "Colaba": (18.9067,72.8147), "Dadar": (19.0178,72.8478), "Juhu": (19.1075,72.8263), "Borivali": (19.2307,72.8567),
   "Lower Parel": (18.9930,72.8300), "Malad": (19.1874,72.8484), "Chembur": (19.0522,72.9005)},
 "Delhi": {"Connaught Place": (28.6315,77.2167), "Saket": (28.5245,77.2066), "Lajpat Nagar": (28.5677,77.2433),
   "Hauz Khas": (28.5494,77.2001), "Karol Bagh": (28.6519,77.1909), "Dwarka": (28.5921,77.0460), "Rohini": (28.7495,77.0565),
   "Vasant Kunj": (28.5200,77.1590), "Janakpuri": (28.6219,77.0878), "Greater Kailash": (28.5482,77.2380)},
 "Hyderabad": {"Banjara Hills": (17.4156,78.4347), "Jubilee Hills": (17.4326,78.4071), "Gachibowli": (17.4401,78.3489),
   "Madhapur": (17.4486,78.3908), "Secunderabad": (17.4399,78.4983), "Kukatpally": (17.4948,78.3996),
   "Begumpet": (17.4440,78.4670), "Ameerpet": (17.4375,78.4483), "Dilsukhnagar": (17.3688,78.5247), "Hitech City": (17.4435,78.3772)},
 "Chennai": {"T Nagar": (13.0418,80.2341), "Anna Nagar": (13.0850,80.2101), "Adyar": (13.0012,80.2565),
   "Velachery": (12.9815,80.2180), "Mylapore": (13.0368,80.2676), "Nungambakkam": (13.0569,80.2425), "Porur": (13.0382,80.1565),
   "Besant Nagar": (13.0002,80.2668), "Sholinganallur": (12.9010,80.2279), "Guindy": (13.0067,80.2206)},
 "Kolkata": {"Park Street": (22.5535,88.3510), "Salt Lake": (22.5800,88.4150), "Ballygunge": (22.5266,88.3660),
   "Howrah": (22.5958,88.2636), "Dum Dum": (22.6230,88.4210), "Behala": (22.4990,88.3190), "New Town": (22.5800,88.4800),
   "Gariahat": (22.5180,88.3660), "Jadavpur": (22.4990,88.3710), "Esplanade": (22.5646,88.3500)},
 "Pune": {"Koregaon Park": (18.5362,73.8940), "Kothrud": (18.5074,73.8077), "Viman Nagar": (18.5679,73.9143),
   "Hinjewadi": (18.5912,73.7389), "Baner": (18.5590,73.7868), "Aundh": (18.5580,73.8075), "Shivajinagar": (18.5308,73.8475),
   "Hadapsar": (18.5089,73.9260), "Wakad": (18.5984,73.7600), "Camp": (18.5130,73.8790)},
 "Jaipur": {"C Scheme": (26.9124,75.8000), "Malviya Nagar": (26.8550,75.8190), "Vaishali Nagar": (26.9050,75.7280),
   "Mansarovar": (26.8480,75.7650), "Bani Park": (26.9370,75.7960), "Tonk Road": (26.8690,75.7960),
   "Jawahar Circle": (26.8430,75.8030), "Raja Park": (26.8970,75.8370), "Sodala": (26.9070,75.7740), "Civil Lines": (26.9230,75.7950)},
}

CATEGORIES = ["Restaurants","Cafes","Gyms","Hotels","Salons","Hospitals","Pharmacies","Supermarkets","Electronics","Bakeries","Opticals"]

NAME_PARTS = {
 "Restaurants": (["Spice","Tandoor","Curry","Royal","Saffron","Urban","Dakshin","Punjabi","Coastal","Zaika","Masala","Annapurna","Green Leaf","Biryani","Rasoi"],
                 ["Kitchen","Darbar","House","Junction","Palace","Bistro","Hub","Express","Garden","Table"]),
 "Cafes": (["Brew","Bean","Daily Grind","Roast","Latte","Mocha","Chai","Cuppa","Steam","Espresso","Beanery","Sip"],
           ["Cafe","Corner","House","Lounge","Works","Bar","Co.","Studio","Hub","Cafe & Bakery"]),
 "Gyms": (["Iron","Fit","Power","Flex","Titan","Muscle","Peak","Core","Vital","Alpha","Pulse","Prime"],
          ["Gym","Fitness","Fitness Club","Health Club","Studio","Arena","Zone","Strength Lab"]),
 "Hotels": (["Grand","Royal","Comfort","Sunrise","Heritage","Orchid","Lotus","Silver Oak","Blue Lagoon","Regal","Palm","Emerald"],
            ["Hotel","Inn","Residency","Suites","Stay","Plaza","Retreat","Lodge"]),
 "Salons": (["Glow","Style","Elite","Charm","Shine","Velvet","Aura","Mirror","Trim","Bella","Chic","Radiance"],
            ["Salon","Unisex Salon","Beauty Studio","Hair Studio","Spa & Salon","Parlour","Lounge"]),
 "Hospitals": (["City","Lifeline","Care","Sanjeevani","Apex","Metro","Sunrise","Healing Touch","Medicare","Wellness","Prime","Trinity"],
               ["Hospital","Multispeciality Hospital","Medical Centre","Clinic & Hospital","Healthcare","Nursing Home"]),
 "Pharmacies": (["Health","Apollo-style","Wellcare","Medico","Cure","Jeevan","Life","Care Plus","Meds","Sanjivani","Trust","Nova"],
                ["Pharmacy","Medicals","Drug Store","Chemist","Medical Store","Health Mart"]),
 "Supermarkets": (["Fresh","Daily","Big","Metro","Value","Green","Family","Smart","Super","Basket","Harvest","Nature's"],
                  ["Mart","Supermarket","Bazaar","Hypermarket","Store","Fresh Market"]),
 "Electronics": (["Digi","Tech","Gadget","Mobi","Volt","Circuit","Byte","Smart","Zone","Pixel","Nova","Electro"],
                 ["Electronics","World","Hub","Mart","Point","Planet","Store","Bazaar"]),
 "Bakeries": (["Sweet","Golden","Crumb","Oven","Fresh Bake","Butter","Cake","Dough","Choco","Sugar","Baker's","Wheat"],
              ["Bakery","Bakehouse","Cake Shop","Patisserie","Bake Studio","Delights","Corner"]),
 "Opticals": (["Vision","Clear","Eye","Optic","Spec","Focus","Lens","Iris","Bright","Sight","Look","Frame"],
              ["Opticals","Optical Store","Eyewear","Eye Care","Spectacle Shop","Vision Centre","Optics"]),
}

PRICES = {  # (label, min, max)
 "Restaurants": [("Affordable (₹200-₹500)",200,500),("Moderate (₹500-₹1000)",500,1000),("Premium (₹1000-₹2000)",1000,2000)],
 "Cafes": [("Budget (< ₹200)",100,200),("Affordable (₹200-₹500)",200,500),("Moderate (₹500-₹1000)",500,1000)],
 "Gyms": [("Affordable (₹200-₹500)",300,500),("Moderate (₹500-₹1000)",800,1500),("Premium (₹1000-₹2000)",1500,2500)],
 "Hotels": [("Moderate (₹500-₹1000)",800,1500),("Premium (₹1000-₹2000)",1500,3000),("Luxury (> ₹2000)",3000,8000)],
 "Salons": [("Budget (< ₹200)",150,300),("Affordable (₹200-₹500)",300,700),("Moderate (₹500-₹1000)",700,1500)],
 "Hospitals": [("Affordable (₹200-₹500)",300,600),("Moderate (₹500-₹1000)",600,1200)],
 "Pharmacies": [("Budget (< ₹200)",50,200),("Affordable (₹200-₹500)",200,500)],
 "Supermarkets": [("Affordable (₹200-₹500)",200,600),("Moderate (₹500-₹1000)",500,1200)],
 "Electronics": [("Moderate (₹500-₹1000)",500,2000),("Premium (₹1000-₹2000)",1000,5000)],
 "Bakeries": [("Budget (< ₹200)",50,200),("Affordable (₹200-₹500)",200,500)],
 "Opticals": [("Affordable (₹200-₹500)",300,800),("Moderate (₹500-₹1000)",800,2500),("Premium (₹1000-₹2000)",2500,6000)],
}
SERVICES = {
 "Restaurants":"Dine-in, Takeaway, Table Reservation, Home Delivery", "Cafes":"Dine-in, Takeaway, Coffee and Snacks, Desserts",
 "Gyms":"Personal Training, Cardio, Weight Training, Group Classes", "Hotels":"Room Service, Free Breakfast, Front Desk 24x7, Airport Pickup",
 "Salons":"Haircut, Styling, Facial, Bridal Makeup", "Hospitals":"Emergency, OPD, Diagnostics, Pharmacy",
 "Pharmacies":"Prescription Medicines, Health Products, Home Delivery", "Supermarkets":"Groceries, Fresh Produce, Household Items, Home Delivery",
 "Electronics":"Mobiles, Laptops, Accessories, Repairs, Warranty Support", "Bakeries":"Cakes, Breads, Pastries, Custom Orders",
 "Opticals":"Eye Testing, Spectacles, Contact Lenses, Sunglasses, Lens Repair",
}
HOURS = {"Restaurants":"11:00 AM - 11:00 PM","Cafes":"8:00 AM - 10:30 PM","Gyms":"5:30 AM - 10:00 PM","Hotels":"Open 24 hours",
 "Salons":"10:00 AM - 8:30 PM","Hospitals":"Open 24 hours","Pharmacies":"8:00 AM - 11:00 PM","Supermarkets":"8:00 AM - 10:00 PM",
 "Electronics":"10:30 AM - 9:00 PM","Bakeries":"7:30 AM - 9:30 PM","Opticals":"10:00 AM - 8:30 PM"}
# probability that each facility is offered, per category
FAC_P = {
 "Restaurants":{"Wi-Fi":.4,"Parking":.5,"AC":.85,"Outdoor Seating":.25,"Home Delivery":.7,"Card Payment":.9,"Washroom":.9,"CCTV":.5,"Wheelchair Access":.3,"Pet Friendly":.1},
 "Cafes":{"Wi-Fi":.85,"Parking":.35,"AC":.9,"Outdoor Seating":.45,"Home Delivery":.5,"Card Payment":.9,"Washroom":.85,"CCTV":.4,"Wheelchair Access":.3,"Pet Friendly":.25},
 "Gyms":{"Wi-Fi":.4,"Parking":.6,"AC":.8,"Outdoor Seating":.0,"Home Delivery":.0,"Card Payment":.85,"Washroom":.95,"CCTV":.8,"Wheelchair Access":.25,"Pet Friendly":.0},
 "Hotels":{"Wi-Fi":.95,"Parking":.8,"AC":.95,"Outdoor Seating":.3,"Home Delivery":.1,"Card Payment":.95,"Washroom":1,"CCTV":.9,"Wheelchair Access":.5,"Pet Friendly":.2},
 "Salons":{"Wi-Fi":.4,"Parking":.3,"AC":.9,"Outdoor Seating":.0,"Home Delivery":.0,"Card Payment":.85,"Washroom":.8,"CCTV":.5,"Wheelchair Access":.2,"Pet Friendly":.05},
 "Hospitals":{"Wi-Fi":.4,"Parking":.85,"AC":.8,"Outdoor Seating":.0,"Home Delivery":.0,"Card Payment":.95,"Washroom":1,"CCTV":.95,"Wheelchair Access":.9,"Pet Friendly":.0},
 "Pharmacies":{"Wi-Fi":.05,"Parking":.3,"AC":.7,"Outdoor Seating":.0,"Home Delivery":.75,"Card Payment":.85,"Washroom":.1,"CCTV":.6,"Wheelchair Access":.35,"Pet Friendly":.0},
 "Supermarkets":{"Wi-Fi":.1,"Parking":.8,"AC":.85,"Outdoor Seating":.0,"Home Delivery":.7,"Card Payment":.95,"Washroom":.7,"CCTV":.9,"Wheelchair Access":.5,"Pet Friendly":.05},
 "Electronics":{"Wi-Fi":.2,"Parking":.5,"AC":.9,"Outdoor Seating":.0,"Home Delivery":.5,"Card Payment":.95,"Washroom":.3,"CCTV":.9,"Wheelchair Access":.3,"Pet Friendly":.0},
 "Bakeries":{"Wi-Fi":.1,"Parking":.3,"AC":.6,"Outdoor Seating":.1,"Home Delivery":.7,"Card Payment":.85,"Washroom":.2,"CCTV":.4,"Wheelchair Access":.2,"Pet Friendly":.05},
 "Opticals":{"Wi-Fi":.1,"Parking":.3,"AC":.9,"Outdoor Seating":.0,"Home Delivery":.35,"Card Payment":.95,"Washroom":.2,"CCTV":.6,"Wheelchair Access":.3,"Pet Friendly":.0},
}
DESC = {
 "Restaurants":"{n} is a well-loved restaurant in {a}, {c}, known for flavourful food, generous portions and friendly service.",
 "Cafes":"{n} is a cosy cafe in {a}, {c}, popular for fresh coffee, light bites and a relaxed place to work or catch up.",
 "Gyms":"{n} is a modern gym in {a}, {c}, with quality equipment, trained coaches and flexible membership plans.",
 "Hotels":"{n} is a comfortable hotel in {a}, {c}, offering clean rooms, courteous staff and easy access to the city.",
 "Salons":"{n} is a trusted salon in {a}, {c}, offering hair, skin and grooming services by experienced stylists.",
 "Hospitals":"{n} is a multi-department healthcare centre in {a}, {c}, with experienced doctors and round-the-clock care.",
 "Pharmacies":"{n} is a dependable pharmacy in {a}, {c}, stocking genuine medicines and health essentials with quick service.",
 "Supermarkets":"{n} is a neighbourhood supermarket in {a}, {c}, offering groceries, fresh produce and household needs at fair prices.",
 "Electronics":"{n} is an electronics store in {a}, {c}, selling mobiles, laptops and accessories with after-sales support.",
 "Bakeries":"{n} is a popular bakery in {a}, {c}, baking fresh breads, cakes and pastries every day.",
 "Opticals":"{n} is an optical shop in {a}, {c}, offering eye tests, spectacles, contact lenses and sunglasses.",
}
STREETS = ["Main Road","Cross Road","Station Road","Market Road","Ring Road","Temple Street","Park Avenue","Lake View Road","Church Street","Nehru Road"]

# ---------------- review text ----------------
OPEN = {
 "pos": ["Really enjoyed my visit.","Great experience overall.","Highly recommended!","Loved this place.","Very happy with everything.","Excellent in every way."],
 "neu": ["It was an okay experience.","Decent place overall.","Average visit, nothing special.","Fine for the price."],
 "neg": ["Quite disappointed with my visit.","Not a great experience.","Would not recommend.","Expected much better."],
}
DETAIL = {
 "Restaurants": {"pos":["The food was delicious and served hot.","Portions were generous and the staff was very polite.","Tasty dishes and a pleasant ambience.","Great flavours and quick service."],
   "neu":["Food was fine but the wait was a bit long.","Taste was average and prices are fair.","Good menu, though it gets crowded."],
   "neg":["The food was cold and service was very slow.","Overpriced for the quality and the place was noisy.","Dishes were bland and the staff seemed uninterested."]},
 "Cafes": {"pos":["The coffee was excellent and the Wi-Fi was fast.","Lovely cozy seating and great desserts.","Perfect spot to work for a few hours.","Friendly baristas and a calm atmosphere."],
   "neu":["Coffee was decent but seating is limited.","Nice place, a little pricey for what you get.","Good snacks, average coffee."],
   "neg":["The coffee was weak and the service was slow.","Too crowded and the Wi-Fi kept dropping.","Overpriced and the staff was rude."]},
 "Gyms": {"pos":["The equipment is modern and well maintained.","Trainers are knowledgeable and motivating.","Clean facility with plenty of space.","Great workout environment and flexible timings."],
   "neu":["Equipment is fine but it gets crowded in the evening.","Decent gym, the fees are on the higher side.","Good trainers, average locker facilities."],
   "neg":["The place is cramped and equipment is often broken.","Poor hygiene and the trainers rarely help.","Too crowded during peak hours and overpriced."]},
 "Hotels": {"pos":["The room was spotless and the staff was very helpful.","Comfortable beds and a great breakfast.","Convenient location and good value for money.","Check-in was smooth and the service was excellent."],
   "neu":["Room was okay but a bit dated.","Good location, average breakfast.","Staff was fine, the Wi-Fi was slow."],
   "neg":["The room was dirty and the AC did not work well.","Noisy rooms and very slow service.","Overpriced for the poor condition of the room."]},
 "Salons": {"pos":["The stylist understood exactly what I wanted.","Very hygienic and professional staff.","Loved my haircut and the service was quick.","Relaxing experience with great results."],
   "neu":["Haircut was fine but the wait was long.","Decent service, slightly expensive.","Okay results, friendly staff."],
   "neg":["The haircut was not what I asked for.","Very long waiting time and poor hygiene.","Overcharged for a basic service."]},
 "Hospitals": {"pos":["Doctors were attentive and explained everything clearly.","Clean wards and a caring nursing staff.","Quick admission and well organised process.","Excellent treatment and helpful staff."],
   "neu":["Good doctors but the waiting time was long.","Facilities are fine, billing was slow.","Decent care, parking is difficult."],
   "neg":["Long waits and the staff was not helpful.","Billing was confusing and very expensive.","Poor cleanliness in the waiting area."]},
 "Pharmacies": {"pos":["All medicines were available and the staff was helpful.","Fast service and fair prices.","Home delivery arrived quickly.","Genuine products and polite pharmacist."],
   "neu":["Usually has what I need, though it gets crowded.","Prices are okay, service is average.","Fine for quick purchases."],
   "neg":["Several medicines were out of stock.","Staff was rude and the billing was slow.","Charged above the printed price."]},
 "Supermarkets": {"pos":["Fresh vegetables and a wide variety of products.","Clean aisles and quick billing.","Good discounts and helpful staff.","Easy parking and everything in one place."],
   "neu":["Good range but the checkout queue is long.","Prices are fair, some items were out of stock.","Decent store, a bit crowded on weekends."],
   "neg":["Produce was not fresh and billing was very slow.","Overpriced and the shelves were messy.","Staff was unhelpful and it was very crowded."]},
 "Electronics": {"pos":["Knowledgeable staff and fair prices.","Genuine products with proper warranty.","Helpful with repairs and after-sales support.","Great range of gadgets to choose from."],
   "neu":["Good selection, prices slightly higher than online.","Service was okay, the wait was long.","Decent store, average support."],
   "neg":["Pushy salespeople and overpriced items.","Repair took far too long.","Warranty support was poor."]},
 "Bakeries": {"pos":["The cakes were fresh and delicious.","Lovely pastries and friendly service.","Their breads are baked fresh every morning.","Custom cake was beautiful and tasted great."],
   "neu":["Cakes are good but a little expensive.","Decent bakery, limited seating.","Fresh items, average variety."],
   "neg":["The cake was dry and stale.","Overpriced for the quality.","Order was late and the staff was careless."]},
 "Opticals": {"pos":["The eye test was thorough and the staff very patient.","Great range of frames at fair prices.","Spectacles were ready on time and fit perfectly.","Helpful advice on lenses and a friendly team."],
   "neu":["Good frames but the delivery took longer than promised.","Decent service, prices slightly high.","Okay experience, limited frame choices."],
   "neg":["The lenses were not made to my prescription.","Delivery was delayed and staff was careless.","Overpriced and the frames were poor quality."]},
}
FIRST = ["Rahul","Sneha","Arjun","Kavya","Vikram","Ananya","Rohan","Meera","Karan","Divya","Sandeep","Pooja","Aditya","Neha","Imran","Priya","Siddharth","Aisha","Manish","Lakshmi","Nikhil","Shreya","Farhan","Tanvi","Harsh","Ishita"]
LAST = ["Mehta","Iyer","Reddy","Nair","Singh","Das","Gupta","Joshi","Malhotra","Rao","Kumar","Verma","Shah","Kapoor","Khan","Sharma","Patel","Menon","Banerjee","Pillai"]


def pick_facilities(cat):
    facs = [f for f, p in FAC_P[cat].items() if random.random() < p]
    while len(facs) < 2:
        f = random.choice([f for f, p in FAC_P[cat].items() if p >= 0.3])
        if f not in facs:
            facs.append(f)
    return ", ".join(facs)


def make_name(cat, used, city):
    pre, suf = NAME_PARTS[cat]
    for _ in range(200):
        name = f"{random.choice(pre)} {random.choice(suf)}"
        if random.random() < 0.3:
            name = "The " + name
        if (name.lower(), city.lower()) not in used:
            used.add((name.lower(), city.lower()))
            return name
    name = f"{random.choice(pre)} {random.choice(suf)} {random.randint(2, 99)}"
    used.add((name.lower(), city.lower()))
    return name


def make_reviews(biz_id, cat, rating, start_id):
    rows = []
    for k in range(random.randint(*REVIEWS_PER_BUSINESS)):
        if rating >= 4.3:
            mood = random.choices(["pos", "neu", "neg"], [.82, .14, .04])[0]
        elif rating >= 3.7:
            mood = random.choices(["pos", "neu", "neg"], [.55, .30, .15])[0]
        else:
            mood = random.choices(["pos", "neu", "neg"], [.25, .35, .40])[0]
        stars = {"pos": random.choice([4, 5, 5]), "neu": 3, "neg": random.choice([1, 2])}[mood]
        text = f"{random.choice(OPEN[mood])} {random.choice(DETAIL[cat][mood])}"
        when = datetime(2026, 12, 1) - timedelta(days=random.randint(3, 540), hours=random.randint(0, 23), minutes=random.randint(0, 59))
        rows.append({"id": start_id + k, "business_id": biz_id,
                     "reviewer_name": f"{random.choice(FIRST)} {random.choice(LAST)}",
                     "rating": stars, "review_text": text, "created_at": when.strftime("%Y-%m-%d %H:%M:%S")})
    return rows


COLUMNS = ["id","name","category","city","area","address","latitude","longitude","rating","review_count","price_range",
           "price_min","price_max","facilities","services","opening_hours","description"]
REV_COLS = ["id","business_id","reviewer_name","rating","review_text","created_at"]


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(BIZ_CSV, os.path.join(DATA, f"businesses_backup_{stamp}.csv"))
    shutil.copy2(REV_CSV, os.path.join(DATA, f"reviews_backup_{stamp}.csv"))
    with open(BIZ_CSV, encoding="utf-8-sig", newline="") as f:
        existing = list(csv.DictReader(f))
    with open(REV_CSV, encoding="utf-8-sig", newline="") as f:
        existing_rev = list(csv.DictReader(f))

    used = {(r["name"].strip().lower(), r["city"].strip().lower()) for r in existing}
    next_b = max(int(r["id"]) for r in existing) + 1
    next_r = max(int(r["id"]) for r in existing_rev) + 1
    new_b, new_r = [], []

    for city, areas in CITIES.items():
        area_names = list(areas)
        for cat in CATEGORIES:
            for i in range(PER_CITY_CATEGORY):
                area = area_names[(i * 3 + random.randint(0, 2)) % len(area_names)]
                lat0, lon0 = areas[area]
                lat, lon = lat0 + random.uniform(-0.011, 0.011), lon0 + random.uniform(-0.011, 0.011)
                name = make_name(cat, used, city)
                rating = round(min(4.9, max(3.0, random.gauss(4.1, 0.45))), 1)
                label, pmin, pmax = random.choice(PRICES[cat])
                new_b.append({
                    "id": next_b, "name": name, "category": cat, "city": city, "area": area,
                    "address": f"{random.randint(1, 250)}, {random.choice(STREETS)}, {area}, {city}",
                    "latitude": round(lat, 5), "longitude": round(lon, 5), "rating": rating,
                    "review_count": int(min(900, max(15, random.lognormvariate(4.6, 0.7)))),
                    "price_range": label, "price_min": pmin, "price_max": pmax,
                    "facilities": pick_facilities(cat), "services": SERVICES[cat],
                    "opening_hours": HOURS[cat], "description": DESC[cat].format(n=name, a=area, c=city)})
                revs = make_reviews(next_b, cat, rating, next_r)
                new_r.extend(revs); next_r += len(revs); next_b += 1

    with open(BIZ_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader()
        for r in existing: w.writerow({k: r.get(k, "") for k in COLUMNS})
        w.writerows(new_b)
    with open(REV_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REV_COLS); w.writeheader()
        for r in existing_rev: w.writerow({k: r.get(k, "") for k in REV_COLS})
        w.writerows(new_r)
    print(f"DONE. Added {len(new_b)} businesses and {len(new_r)} reviews.")
    print(f"Totals now: {len(existing) + len(new_b)} businesses, {len(existing_rev) + len(new_r)} reviews.")
    print("Next: delete data/local_business.db and run: streamlit run app.py")


if __name__ == "__main__":
    main()
