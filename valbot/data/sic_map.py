"""SIC code -> GICS-style sector and industry (one table, used live and in backtests).

Sector ranges are checked in order and the first match wins, so narrow exceptions
come before the broad ranges they carve out of. The mapping is an approximation of
GICS from the 4-digit SIC code; yfinance's sector is for reports only."""
from __future__ import annotations

REIT_SIC = 6798

# (low, high, sector), inclusive, first match wins.
_SECTOR_RANGES: list[tuple[int, int, str]] = [
    # --- exceptions inside broad ranges ---
    (1520, 1531, "Consumer Discretionary"),   # homebuilders
    (2830, 2836, "Health Care"),              # pharma, biologics
    (2840, 2844, "Consumer Staples"),         # soaps, cosmetics
    (3570, 3579, "Information Technology"),   # computers, office equipment
    (3630, 3639, "Consumer Discretionary"),   # household appliances
    (3651, 3652, "Consumer Discretionary"),   # household audio/video
    (3660, 3679, "Information Technology"),   # comms equipment, semis, components
    (3710, 3716, "Consumer Discretionary"),   # motor vehicles
    (3750, 3751, "Consumer Discretionary"),   # motorcycles, bicycles
    (3820, 3834, "Information Technology"),   # instruments, optics
    (3840, 3859, "Health Care"),              # medical devices
    (3860, 3879, "Consumer Discretionary"),   # photo equipment, watches
    (4812, 4813, "Communication Services"),
    (4830, 4841, "Communication Services"),
    (4899, 4899, "Communication Services"),
    (4950, 4959, "Industrials"),              # sanitary services
    (5120, 5129, "Health Care"),              # drug wholesale
    (5170, 5179, "Energy"),                   # petroleum wholesale
    (5331, 5331, "Consumer Staples"),         # variety stores (big-box)
    (5912, 5912, "Consumer Staples"),         # drug stores
    (6770, 6770, "Financials"),               # blank check companies
    (7310, 7319, "Communication Services"),   # advertising
    (7370, 7379, "Information Technology"),   # software, data processing
    (8731, 8734, "Health Care"),              # R&D / testing labs
    # --- financials and real estate (per spec) ---
    (6000, 6299, "Financials"),
    (6300, 6411, "Financials"),
    (6500, 6799, "Real Estate"),              # includes REITs (6798), excluded by is_reit
    (6800, 6999, "Financials"),
    # --- everything else, by major group ---
    (100, 999, "Consumer Staples"),           # agriculture
    (1000, 1099, "Materials"),
    (1200, 1399, "Energy"),
    (1400, 1499, "Materials"),
    (1500, 1799, "Industrials"),
    (2000, 2199, "Consumer Staples"),
    (2200, 2399, "Consumer Discretionary"),
    (2400, 2499, "Materials"),
    (2500, 2599, "Consumer Discretionary"),
    (2600, 2699, "Materials"),
    (2700, 2799, "Communication Services"),
    (2800, 2899, "Materials"),
    (2900, 2999, "Energy"),
    (3000, 3099, "Materials"),
    (3100, 3199, "Consumer Discretionary"),
    (3200, 3399, "Materials"),
    (3400, 3599, "Industrials"),
    (3600, 3699, "Industrials"),
    (3700, 3799, "Industrials"),
    (3800, 3899, "Industrials"),
    (3900, 3999, "Consumer Discretionary"),
    (4000, 4599, "Industrials"),
    (4600, 4699, "Energy"),                   # pipelines
    (4700, 4799, "Industrials"),
    (4800, 4899, "Communication Services"),
    (4900, 4999, "Utilities"),
    (5000, 5199, "Consumer Staples"),
    (5200, 5399, "Consumer Discretionary"),
    (5400, 5499, "Consumer Staples"),
    (5500, 5999, "Consumer Discretionary"),
    (7000, 7099, "Consumer Discretionary"),
    (7200, 7299, "Consumer Discretionary"),
    (7300, 7399, "Industrials"),
    (7500, 7599, "Consumer Discretionary"),
    (7600, 7699, "Industrials"),
    (7800, 7899, "Communication Services"),
    (7900, 7999, "Consumer Discretionary"),
    (8000, 8099, "Health Care"),
    (8100, 8199, "Industrials"),
    (8200, 8299, "Consumer Discretionary"),
    (8300, 8399, "Health Care"),
    (8700, 8799, "Industrials"),
    (9000, 9999, "Industrials"),
]
_DEFAULT_SECTOR = "Industrials"

# SIC 3-digit group descriptions, keyed by any SIC inside the group (normalised below).
_GROUPS: dict[int, str] = {
    100: "Agricultural Production - Crops", 200: "Agricultural Production - Livestock",
    700: "Agricultural Services", 800: "Forestry", 900: "Fishing, Hunting and Trapping",
    1000: "Metal Mining", 1040: "Gold and Silver Ores", 1220: "Coal Mining",
    1310: "Crude Petroleum and Natural Gas", 1380: "Oil and Gas Field Services",
    1400: "Mining of Nonmetallic Minerals", 1520: "Residential Building Construction",
    1530: "Operative Builders", 1600: "Heavy Construction", 1700: "Construction - Special Trade",
    2000: "Food and Kindred Products", 2010: "Meat Products", 2020: "Dairy Products",
    2030: "Canned and Preserved Foods", 2040: "Grain Mill Products", 2050: "Bakery Products",
    2060: "Sugar and Confectionery", 2070: "Fats and Oils", 2080: "Beverages",
    2090: "Miscellaneous Food Preparations", 2100: "Tobacco Products",
    2200: "Textile Mill Products", 2300: "Apparel", 2400: "Lumber and Wood Products",
    2500: "Household Furniture", 2520: "Office Furniture", 2600: "Paper and Allied Products",
    2650: "Paperboard Containers", 2670: "Converted Paper Products", 2700: "Printing and Publishing",
    2711: "Newspapers", 2730: "Book Publishing", 2750: "Commercial Printing",
    2800: "Chemicals", 2810: "Industrial Inorganic Chemicals", 2820: "Plastic Materials and Synthetics",
    2830: "Drugs", 2840: "Soap, Cleaners and Toilet Goods", 2860: "Industrial Organic Chemicals",
    2870: "Agricultural Chemicals", 2890: "Miscellaneous Chemical Products",
    2900: "Petroleum Refining", 2990: "Miscellaneous Petroleum Products",
    3000: "Rubber and Plastics Products", 3010: "Tires and Inner Tubes", 3080: "Plastics Products",
    3100: "Leather Products", 3140: "Footwear", 3200: "Stone, Clay and Glass Products",
    3210: "Flat Glass", 3220: "Glass Containers", 3240: "Cement", 3270: "Concrete, Gypsum and Plaster",
    3300: "Primary Metal Industries", 3310: "Steel Works and Blast Furnaces",
    3330: "Primary Smelting of Nonferrous Metals", 3350: "Rolling and Drawing of Nonferrous Metals",
    3400: "Fabricated Metal Products", 3410: "Metal Cans and Shipping Containers",
    3440: "Fabricated Structural Metal", 3460: "Metal Forgings and Stampings",
    3480: "Ordnance and Accessories", 3490: "Miscellaneous Fabricated Metal Products",
    3510: "Engines and Turbines", 3520: "Farm and Garden Machinery", 3530: "Construction and Mining Machinery",
    3550: "Special Industry Machinery", 3560: "General Industrial Machinery", 3570: "Computer and Office Equipment",
    3580: "Refrigeration and Service Industry Machinery", 3590: "Miscellaneous Industrial Machinery",
    3600: "Electronic and Electrical Equipment", 3610: "Electric Transmission Equipment",
    3620: "Electrical Industrial Apparatus", 3630: "Household Appliances", 3640: "Electric Lighting and Wiring",
    3650: "Household Audio and Video Equipment", 3660: "Communications Equipment",
    3670: "Electronic Components and Semiconductors", 3690: "Miscellaneous Electrical Equipment",
    3710: "Motor Vehicles and Equipment", 3720: "Aircraft and Parts", 3730: "Ship and Boat Building",
    3740: "Railroad Equipment", 3750: "Motorcycles, Bicycles and Parts", 3760: "Guided Missiles and Space Vehicles",
    3790: "Miscellaneous Transportation Equipment", 3810: "Search, Detection and Navigation Instruments",
    3820: "Laboratory and Measuring Instruments", 3830: "Optical Instruments and Lenses",
    3840: "Surgical, Medical and Dental Instruments", 3850: "Ophthalmic Goods", 3860: "Photographic Equipment",
    3870: "Watches, Clocks and Parts", 3900: "Miscellaneous Manufacturing", 3910: "Jewelry, Silverware",
    3940: "Toys, Games and Sporting Goods", 4000: "Railroads", 4100: "Local and Interurban Passenger Transit",
    4210: "Trucking", 4400: "Water Transportation", 4500: "Air Transportation", 4510: "Air Transport, Scheduled",
    4600: "Pipelines", 4700: "Transportation Services", 4810: "Telephone Communications",
    4830: "Radio and Television Broadcasting", 4840: "Cable and Pay Television", 4890: "Communications Services, NEC",
    4900: "Electric, Gas and Sanitary Services", 4910: "Electric Services", 4920: "Natural Gas Transmission and Distribution",
    4930: "Combination Utilities", 4940: "Water Supply", 4950: "Sanitary Services",
    5000: "Wholesale - Durable Goods", 5010: "Wholesale - Motor Vehicles and Parts", 5040: "Wholesale - Professional Equipment",
    5060: "Wholesale - Electrical Goods", 5070: "Wholesale - Hardware and Plumbing", 5090: "Wholesale - Misc Durable Goods",
    5100: "Wholesale - Nondurable Goods", 5120: "Wholesale - Drugs and Proprietaries", 5140: "Wholesale - Groceries",
    5170: "Wholesale - Petroleum Products", 5200: "Retail - Building Materials", 5210: "Retail - Lumber and Building Materials",
    5230: "Retail - Paint, Glass and Wallpaper", 5260: "Retail - Garden Supplies", 5300: "Retail - General Merchandise",
    5310: "Retail - Department Stores", 5330: "Retail - Variety Stores", 5400: "Retail - Food Stores",
    5410: "Retail - Grocery Stores", 5500: "Retail - Auto Dealers and Gasoline Stations",
    5600: "Retail - Apparel and Accessory Stores", 5650: "Retail - Family Clothing Stores",
    5700: "Retail - Home Furniture and Equipment", 5730: "Retail - Radio, TV and Consumer Electronics",
    5800: "Retail - Eating and Drinking Places", 5810: "Retail - Eating Places", 5900: "Retail - Miscellaneous",
    5910: "Retail - Drug Stores", 5940: "Retail - Hobby, Toy and Game Shops", 5960: "Retail - Nonstore Retailers",
    6000: "Depository Institutions", 6020: "Commercial Banks", 6030: "Savings Institutions",
    6100: "Non-depository Credit Institutions", 6140: "Personal Credit Institutions", 6150: "Business Credit Institutions",
    6160: "Mortgage Bankers and Loan Correspondents", 6200: "Security and Commodity Brokers",
    6210: "Security Brokers and Dealers", 6280: "Investment Advice", 6300: "Insurance Carriers",
    6310: "Life Insurance", 6320: "Accident and Health Insurance", 6330: "Fire, Marine and Casualty Insurance",
    6350: "Surety Insurance", 6360: "Title Insurance", 6390: "Insurance Carriers, NEC",
    6400: "Insurance Agents, Brokers and Service", 6500: "Real Estate", 6510: "Real Estate Operators and Lessors",
    6530: "Real Estate Agents and Managers", 6550: "Land Subdividers and Developers",
    6700: "Holding and Other Investment Offices", 6770: "Blank Checks", 6790: "Miscellaneous Investing",
    6794: "Patent Owners and Lessors", 6798: "Real Estate Investment Trusts",
    7000: "Hotels, Rooming Houses and Camps", 7200: "Personal Services", 7300: "Business Services",
    7310: "Advertising", 7340: "Services to Dwellings and Buildings", 7350: "Equipment Rental and Leasing",
    7360: "Personnel Supply Services", 7370: "Computer Services and Software", 7380: "Miscellaneous Business Services",
    7500: "Automotive Repair and Services", 7600: "Miscellaneous Repair Services", 7800: "Motion Pictures",
    7810: "Motion Picture Production", 7830: "Motion Picture Theaters", 7900: "Amusement and Recreation Services",
    8000: "Health Services", 8050: "Nursing and Personal Care Facilities", 8060: "Hospitals",
    8070: "Medical and Dental Laboratories", 8090: "Miscellaneous Health Services", 8100: "Legal Services",
    8200: "Educational Services", 8300: "Social Services", 8700: "Engineering and Management Services",
    8710: "Engineering and Architectural Services", 8731: "Commercial Physical and Biological Research",
    8740: "Management Services", 8900: "Services, NEC", 9100: "Public Administration",
}
_GROUP_BY_PREFIX: dict[int, str] = {}
for _k, _v in _GROUPS.items():
    _GROUP_BY_PREFIX.setdefault(_k // 10, _v)


def sector_for_sic(sic: int) -> str:
    """One of the 11 GICS sector names for a SIC code."""
    for low, high, sector in _SECTOR_RANGES:
        if low <= sic <= high:
            return sector
    return _DEFAULT_SECTOR


def industry_for_sic(sic: int) -> str:
    """Description of the SIC 3-digit group (sic // 10)."""
    return _GROUP_BY_PREFIX.get(sic // 10, f"SIC Group {sic // 10}0")


def is_reit(sic: int | None) -> bool:
    return sic == REIT_SIC
