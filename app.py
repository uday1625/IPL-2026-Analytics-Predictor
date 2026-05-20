import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import difflib

# --- PAGE CONFIG ---
st.set_page_config(page_title="IPL Analytics & Predictor", page_icon="🏏", layout="wide")

st.markdown("""
<style>
div[data-testid="stMetricValue"] > div {
    font-size: 1.5rem !important; 
    white-space: pre-wrap !important;
}
</style>
""", unsafe_allow_html=True)

# --- UNIVERSAL TEAM MAPPER ---
def get_short_team(name):
    t = str(name).strip().lower()
    if 'chennai' in t or t == 'csk': return 'CSK'
    if 'delhi' in t or t == 'dc': return 'DC'
    if 'guj' in t or t == 'gt': return 'GT'
    if 'kolkata' in t or t == 'kkr': return 'KKR'
    if 'lucknow' in t or t == 'lsg': return 'LSG'
    if 'mumbai' in t or t == 'mi': return 'MI'
    if 'punjab' in t or t == 'pbks': return 'PBKS'
    if 'rajasthan' in t or t == 'rr': return 'RR'
    if 'royal' in t or 'bangalore' in t or 'bengaluru' in t or t == 'rcb': return 'RCB'
    if 'sunrisers' in t or 'hyderabad' in t or t == 'srh': return 'SRH'
    return str(name).strip()

FULL_TEAM_NAMES = {
    'CSK': 'Chennai Super Kings', 'DC': 'Delhi Capitals', 'GT': 'Gujarat Titans',
    'KKR': 'Kolkata Knight Riders', 'LSG': 'Lucknow Super Giants', 'MI': 'Mumbai Indians',
    'PBKS': 'Punjab Kings', 'RR': 'Rajasthan Royals', 'RCB': 'Royal Challengers Bengaluru',
    'SRH': 'Sunrisers Hyderabad'
}

@st.cache_data
def load_data():
    venues_df = pd.read_csv('data/venues.csv')
    points_df = pd.read_csv('data/points_table.csv')
    batting_df = pd.read_csv('data/batting_stats.csv')
    bowling_df = pd.read_csv('data/bowling_stats.csv')
    matches_df = pd.read_csv('data/matches.csv') 
    squads_df = pd.read_csv('data/squads.csv') 
    
    squads_df['short_team'] = squads_df['team_name'].apply(get_short_team)
    batting_df['short_team'] = batting_df['team'].apply(get_short_team)
    bowling_df['short_team'] = bowling_df['team'].apply(get_short_team)
    
    for df in [venues_df, points_df, batting_df, bowling_df, matches_df, squads_df]:
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.strip()

    t1 = matches_df[['match_id', 'team1', 'first_ings_score']].rename(columns={'team1':'team', 'first_ings_score':'score'})
    t2 = matches_df[['match_id', 'team2', 'second_ings_score']].rename(columns={'team2':'team', 'second_ings_score':'score'})
    match_totals = pd.concat([t1, t2]).dropna()
    match_totals['short_team'] = match_totals['team'].apply(get_short_team)

    teams = sorted([FULL_TEAM_NAMES.get(get_short_team(t), t) for t in points_df['team'].unique()])
    venues = sorted(venues_df['venue_stadium'].unique())
    return teams, venues, points_df, batting_df, bowling_df, match_totals, squads_df

teams, venues, points_df, batting_df, bowling_df, match_totals, squads_df = load_data()

try:
    pipe = joblib.load('models/ipl_model.pkl')
except Exception as e:
    st.error("🚨 Model not found! Please run 'python train_model.py' in your terminal first.")
    st.stop()

st.title("🏏 IPL 2026 Analytics & Match Predictor")

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Live Prediction", "🏆 Points Table", "🔥 Complete Stats", "📊 Team & Player Insights"])

# --- TAB 1: LIVE PREDICTION ---
with tab1:
    st.markdown("### Second Innings Win Probability Predictor")
    col1, col2, col3 = st.columns(3)
    with col1: batting_team = st.selectbox('Chasing Team (Batting)', teams)
    with col2: bowling_team = st.selectbox('Defending Team (Bowling)', teams)
    with col3: selected_venue = st.selectbox('Match Venue', venues)
        
    if batting_team == bowling_team: st.warning("⚠️ Batting and Bowling teams cannot be the same!")
    st.markdown("---")
    
    col4, col5, col6, col7 = st.columns(4)
    with col4: target = st.number_input('Target Score', min_value=1, max_value=350, value=180, step=1)
    with col5: score = st.number_input('Current Score', min_value=0, max_value=350, value=90, step=1)
    with col6: overs = st.number_input('Overs Completed', min_value=0.1, max_value=19.5, value=10.0, step=0.1)
    with col7: wickets = st.number_input('Wickets Fallen', min_value=0, max_value=9, value=2, step=1)

    if st.button('Predict Win Probability', type="primary"):
        if batting_team == bowling_team:
            st.error("Cannot proceed! Teams must be different.")
        else:
            runs_left = target - score
            completed_overs_int = int(overs)
            balls_completed = (completed_overs_int * 6) + round((overs - completed_overs_int) * 10)
            balls_left = 120 - balls_completed
            wickets_left = 10 - wickets
            crr = score / (balls_completed / 6) if balls_completed > 0 else 0
            rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

            bat_short = get_short_team(batting_team)
            bowl_short = get_short_team(bowling_team)

            input_df = pd.DataFrame({
                'batting_team': [bat_short], 'bowling_team': [bowl_short], 'venue': [selected_venue],
                'runs_left': [runs_left], 'balls_left': [balls_left], 'wickets_left': [wickets_left],
                'target': [target], 'crr': [crr], 'rrr': [rrr]
            })
            
            result = pipe.predict_proba(input_df)
            win_prob = round(result[0][1] * 100)
            loss_prob = round(result[0][0] * 100)

            c1, c2 = st.columns(2)
            with c1: st.success(f"🟩 **{batting_team}** Win Chances: {win_prob}%")
            with c2: st.error(f"🟥 **{bowling_team}** Win Chances: {loss_prob}%")
            st.progress(win_prob / 100)

# --- TAB 2 & 3: TABLES ---
with tab2: st.dataframe(points_df, use_container_width=True, hide_index=True)

with tab3: 
    st.markdown("### 🏏 Complete Tournament Statistics")
    colA, colB = st.columns(2)
    with colA:
        st.write("**All Batters**")
        st.dataframe(batting_df[['batsman', 'team', 'runs', 'average', 'strike_rate', 'high_score']], use_container_width=True, hide_index=True)
    with colB:
        st.write("**All Bowlers**")
        st.dataframe(bowling_df[['bowler', 'team', 'wickets', 'economy', 'avg', 'bbi']], use_container_width=True, hide_index=True)

# --- TAB 4: DEEP ANALYTICS ---
with tab4:
    def short_name(name):
        parts = str(name).split()
        return f"{parts[0]} {parts[1][0]}." if len(parts) > 1 else parts[0]

    # Smart matcher for players
    def get_player_data(player_name, df, col_name):
        if df.empty or player_name == "No Players Found": return pd.DataFrame()
        p_name = str(player_name).strip().lower()
        df_names = df[col_name].astype(str).str.strip().str.lower()
        
        match = df[df_names == p_name]
        if not match.empty: return match.head(1)
            
        p_clean = "".join(p_name.split())
        match = df[df_names.apply(lambda x: "".join(x.split())) == p_clean]
        if not match.empty: return match.head(1)
            
        close_matches = difflib.get_close_matches(p_name, df_names.tolist(), n=1, cutoff=0.6)
        if close_matches:
            return df[df_names == close_matches[0]].head(1)
            
        match = df[df_names.apply(lambda x: p_name in x or x in p_name)]
        if not match.empty: return match.head(1)
            
        return pd.DataFrame()

    st.header("📊 Deep Team & Player Analytics")
    
    selected_full_team = st.selectbox("Select Team for Analysis", teams)
    short_team_code = get_short_team(selected_full_team)
    
    t_batters = batting_df[batting_df['short_team'] == short_team_code].copy()
    t_bowlers = bowling_df[bowling_df['short_team'] == short_team_code].copy()
    t_matches = match_totals[match_totals['short_team'] == short_team_code].copy()
    
    st.markdown(f"#### 🏆 {selected_full_team} - Overall Stats")
    tkpi1, tkpi2, tkpi3, tkpi4, tkpi5 = st.columns(5)
    
    top_scorer = t_batters.sort_values(by='runs', ascending=False).iloc[0] if not t_batters.empty else None
    top_wicket = t_bowlers.sort_values(by='wickets', ascending=False).iloc[0] if not t_bowlers.empty else None
    
    with tkpi1: st.metric("Average Total Score", f"{int(t_matches['score'].mean())}" if not t_matches.empty else "N/A")
    with tkpi2: st.metric("Highest Total", f"{int(t_matches['score'].max())}" if not t_matches.empty else "N/A")
    with tkpi3: st.metric("Lowest Total", f"{int(t_matches['score'].min())}" if not t_matches.empty else "N/A")
    with tkpi4: st.metric("Highest Scorer", f"{short_name(top_scorer['batsman'])} ({top_scorer['runs']})" if top_scorer is not None else "N/A")
    with tkpi5: st.metric("Highest Wickets", f"{short_name(top_wicket['bowler'])} ({top_wicket['wickets']})" if top_wicket is not None else "N/A")
    
    st.markdown("---")
    st.markdown(f"#### 👤 Player Analysis ({selected_full_team})")
    
    # Standardize player names to Title Case to remove duplicates
    team_squad = squads_df[squads_df['short_team'] == short_team_code]['player'].tolist()
    team_stats_players = t_batters['batsman'].tolist() + t_bowlers['bowler'].tolist()
    
    all_players_raw = team_squad + team_stats_players
    all_combined_players = sorted(list(set([str(p).strip().title() for p in all_players_raw if str(p).lower() != 'nan'])))
    
    if not all_combined_players: all_combined_players = ["No Players Found"]
    
    selected_player = st.selectbox("Select Player", options=all_combined_players)
    
    # --- NEW: PLAYER PROFILE BADGE ---
    squad_profile = get_player_data(selected_player, squads_df[squads_df['short_team'] == short_team_code], 'player')
    if not squad_profile.empty:
        role = squad_profile.iloc[0]['role']
        nat = squad_profile.iloc[0]['nationality']
        st.info(f"**📌 Profile:** {role} | 🌍 {nat}")
    else:
        st.info("📌 Profile: Stats available, but detailed profile not found in squad list.")

    p_bat = get_player_data(selected_player, t_batters, 'batsman')
    p_bowl = get_player_data(selected_player, t_bowlers, 'bowler')
    
    pkpi1, pkpi2, pkpi3, pkpi4, pkpi5 = st.columns(5)
    
    if not p_bat.empty:
        bat_data = p_bat.iloc[0]
        with pkpi1: st.metric("Runs", bat_data['runs'])
        with pkpi2: st.metric("Strike Rate", bat_data['strike_rate'])
        with pkpi3: st.metric("Average", bat_data['average'])
        with pkpi4: st.metric("Sixes (6s)", bat_data['sixes'])
        with pkpi5: st.metric("Fours (4s)", bat_data['fours'])
    else:
        with pkpi1: st.metric("Runs", "DNP") 
        with pkpi2: st.metric("Strike Rate", "-")
        with pkpi3: st.metric("Average", "-")
        with pkpi4: st.metric("Sixes (6s)", "-")
        with pkpi5: st.metric("Fours (4s)", "-")
    
    bkpi1, bkpi2, bkpi3, bkpi4 = st.columns(4)
    if not p_bowl.empty:
        bowl_data = p_bowl.iloc[0]
        with bkpi1: st.metric("Wickets", bowl_data['wickets'])
        with bkpi2: st.metric("Economy", bowl_data['economy'])
        with bkpi3: st.metric("Bowling Avg", bowl_data['avg'])
        with bkpi4: st.metric("Best Bowling", str(bowl_data['bbi']))
    else:
        with bkpi1: st.metric("Wickets", "DNP")
        with bkpi2: st.metric("Economy", "-")
        with bkpi3: st.metric("Bowling Avg", "-")
        with bkpi4: st.metric("Best Bowling", "-")

    if p_bat.empty and p_bowl.empty and selected_player != "No Players Found":
        st.warning(f"⚠️ {selected_player} has not batted or bowled in the tournament yet, hence stats are DNP (Did Not Play).")

    st.markdown("---")
    st.markdown(f"#### 📈 Visual Analytics - {short_team_code}")
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.write(f"**{selected_player} - Runs Breakdown**")
        if not p_bat.empty and bat_data['runs'] > 0:
            runs_4 = bat_data['fours'] * 4
            runs_6 = bat_data['sixes'] * 6
            runs_running = bat_data['runs'] - (runs_4 + runs_6)
            
            donut_data = pd.DataFrame({'Source': ['Fours', 'Sixes', 'Running'], 'Runs': [runs_4, runs_6, runs_running if runs_running > 0 else 0]})
            fig_donut = px.pie(donut_data, values='Runs', names='Source', hole=0.5, color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No runs scored yet to display Donut Chart.")

    with chart_col2:
        st.write(f"**All Run Scorers of {short_team_code}**")
        if not t_batters.empty:
            all_bat = t_batters.sort_values(by='runs', ascending=False).copy()
            all_bat['short_name'] = all_bat['batsman'].apply(short_name)
            fig_bar = px.bar(all_bat, x='short_name', y='runs', text_auto=True, color='runs', color_continuous_scale='Blues')
            fig_bar.update_xaxes(tickmode='linear', tickangle=-45) 
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No team batting data available.")
        
    chart_col3, chart_col4 = st.columns(2)
    
    with chart_col3:
        st.write(f"**{short_team_code} Batters - SR vs Avg**")
        if not t_batters.empty:
            fig_scatter = px.scatter(t_batters, x='average', y='strike_rate', size='runs', color='batsman', hover_name='batsman')
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("No team batting data available.")

    with chart_col4:
        st.write(f"**{short_team_code} - Match by Match Score**")
        if not t_matches.empty:
            t_matches['Match No.'] = range(1, len(t_matches) + 1)
            fig_line = px.line(t_matches, x='Match No.', y='score', markers=True)
            fig_line.update_traces(line_color='#FF4B4B', marker=dict(size=8))
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Match data not available.")