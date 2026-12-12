# Pro site team names: appended to team_names.R by make_pro_app.R.
# MLB codes are Statcast's; Triple-A codes get "_AAA" from statcast_to_trackman.py
# (COL is Colorado in MLB but Columbus in Triple-A).
TEAM_NAME_MAP <- c(TEAM_NAME_MAP,
  "ARI" = "Arizona Diamondbacks", "AZ" = "Arizona Diamondbacks", "ATL" = "Atlanta Braves", "BAL" = "Baltimore Orioles",
  "BOS" = "Boston Red Sox", "CHC" = "Chicago Cubs", "CWS" = "Chicago White Sox", "CIN" = "Cincinnati Reds",
  "CLE" = "Cleveland Guardians", "COL" = "Colorado Rockies", "DET" = "Detroit Tigers", "HOU" = "Houston Astros",
  "KC" = "Kansas City Royals", "LAA" = "Los Angeles Angels", "LAD" = "Los Angeles Dodgers", "MIA" = "Miami Marlins",
  "MIL" = "Milwaukee Brewers", "MIN" = "Minnesota Twins", "NYM" = "New York Mets", "NYY" = "New York Yankees",
  "OAK" = "Athletics", "ATH" = "Athletics", "PHI" = "Philadelphia Phillies", "PIT" = "Pittsburgh Pirates",
  "SD" = "San Diego Padres", "SF" = "San Francisco Giants", "SEA" = "Seattle Mariners", "STL" = "St. Louis Cardinals",
  "TB" = "Tampa Bay Rays", "TEX" = "Texas Rangers", "TOR" = "Toronto Blue Jays", "WSH" = "Washington Nationals",
  # Triple-A, International League
  "BUF_AAA" = "Buffalo Bisons", "CLT_AAA" = "Charlotte Knights", "COL_AAA" = "Columbus Clippers",
  "DUR_AAA" = "Durham Bulls", "GWN_AAA" = "Gwinnett Stripers", "IND_AAA" = "Indianapolis Indians",
  "IOW_AAA" = "Iowa Cubs", "JAX_AAA" = "Jacksonville Jumbo Shrimp", "LHV_AAA" = "Lehigh Valley IronPigs",
  "LOU_AAA" = "Louisville Bats", "MEM_AAA" = "Memphis Redbirds", "NAS_AAA" = "Nashville Sounds",
  "NOR_AAA" = "Norfolk Tides", "OMA_AAA" = "Omaha Storm Chasers", "ROC_AAA" = "Rochester Red Wings",
  "STP_AAA" = "St. Paul Saints", "SWB_AAA" = "Scranton/Wilkes-Barre RailRiders", "SYR_AAA" = "Syracuse Mets",
  "TOL_AAA" = "Toledo Mud Hens", "WOR_AAA" = "Worcester Red Sox",
  # Triple-A, Pacific Coast League
  "ABQ_AAA" = "Albuquerque Isotopes", "ELP_AAA" = "El Paso Chihuahuas", "LV_AAA" = "Las Vegas Aviators",
  "OKC_AAA" = "Oklahoma City Comets", "RNO_AAA" = "Reno Aces", "RR_AAA" = "Round Rock Express",
  "SAC_AAA" = "Sacramento River Cats", "SL_AAA" = "Salt Lake Bees", "SUG_AAA" = "Sugar Land Space Cowboys",
  "TAC_AAA" = "Tacoma Rainiers")
# Savant's minors search may use other Triple-A codes; any code not listed
# here just shows as the raw code, nothing breaks.

# The college list treats "SEA" as a practice-team code; in MLB it's the Mariners
PRACTICE_TEAM_CODES <- setdiff(PRACTICE_TEAM_CODES, "SEA")

# Single-A Florida State League (codes get "_A" from statcast_to_trackman.py)
TEAM_NAME_MAP <- c(TEAM_NAME_MAP,
  "BRD_A" = "Bradenton Marauders", "CLR_A" = "Clearwater Threshers", "DBT_A" = "Daytona Tortugas",
  "DUN_A" = "Dunedin Blue Jays", "FTM_A" = "Fort Myers Mighty Mussels", "JUP_A" = "Jupiter Hammerheads",
  "LAK_A" = "Lakeland Flying Tigers", "PMB_A" = "Palm Beach Cardinals", "SLU_A" = "St. Lucie Mets",
  "TAM_A" = "Tampa Tarpons")

# Arizona Fall League (codes get "_AFL" from statcast_to_trackman.py). These are
# the Stats API abbreviations; a code not listed just shows as the raw code.
TEAM_NAME_MAP <- c(TEAM_NAME_MAP,
  "GDD_AFL" = "Glendale Desert Dogs", "MES_AFL" = "Mesa Solar Sox", "MSS_AFL" = "Mesa Solar Sox",
  "PEO_AFL" = "Peoria Javelinas", "SRR_AFL" = "Salt River Rafters", "SCO_AFL" = "Scottsdale Scorpions",
  "SUR_AFL" = "Surprise Saguaros")
