import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# Set page configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load data
@st.cache_data
def load_data():
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, 'outputs', 'segmented_customers.csv')
    summary_path = os.path.join(base_dir, 'outputs', 'cluster_summary.csv')
    
    try:
        df = pd.read_csv(data_path)
        summary = pd.read_csv(summary_path)
        return df, summary
    except FileNotFoundError:
        st.error("Data files not found. Please run the clustering script first.")
        return pd.DataFrame(), pd.DataFrame()

df, summary = load_data()

if not df.empty:
    # -------------------------------------------------------------------------
    # SIDEBAR FILTERS
    # -------------------------------------------------------------------------
    st.sidebar.header("🔍 Filters")
    
    # Segment Filter
    all_segments = ["All"] + list(df['SegmentName'].unique())
    selected_segment = st.sidebar.selectbox("Select Segment", all_segments)
    
    # Gender Filter
    all_genders = ["All"] + list(df['Gender'].unique())
    selected_gender = st.sidebar.selectbox("Select Gender", all_genders)
    
    # Age Range Filter
    min_age, max_age = int(df['Age'].min()), int(df['Age'].max())
    age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))
    
    # Income Range Filter
    min_income, max_income = int(df['AnnualIncome'].min()), int(df['AnnualIncome'].max())
    income_range = st.sidebar.slider("Annual Income Range", min_income, max_income, (min_income, max_income))

    # Apply Filters
    filtered_df = df.copy()
    if selected_segment != "All":
        filtered_df = filtered_df[filtered_df['SegmentName'] == selected_segment]
    if selected_gender != "All":
        filtered_df = filtered_df[filtered_df['Gender'] == selected_gender]
        
    filtered_df = filtered_df[
        (filtered_df['Age'] >= age_range[0]) & (filtered_df['Age'] <= age_range[1]) &
        (filtered_df['AnnualIncome'] >= income_range[0]) & (filtered_df['AnnualIncome'] <= income_range[1])
    ]

    # -------------------------------------------------------------------------
    # MAIN DASHBOARD HEADER
    # -------------------------------------------------------------------------
    st.title("📊 Customer Segmentation Analytics Dashboard")
    st.markdown("This dashboard provides insights into customer segments based on demographic and behavioral data.")

    # -------------------------------------------------------------------------
    # SECTION 1 — KPI CARDS
    # -------------------------------------------------------------------------
    st.header("📈 Key Performance Indicators (KPIs)")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Customers", f"{len(filtered_df):,}")
    with col2:
        num_segments = df['SegmentName'].nunique() if selected_segment == "All" else 1
        st.metric("Segments", num_segments)
    with col3:
        avg_income = filtered_df['AnnualIncome'].mean()
        st.metric("Avg Annual Income", f"${avg_income:,.0f}")
    with col4:
        avg_spending = filtered_df['SpendingScore'].mean()
        st.metric("Avg Spending Score", f"{avg_spending:.1f}/100")
    with col5:
        avg_aov = filtered_df['AverageOrderValue'].mean()
        st.metric("Avg Order Value", f"${avg_aov:,.2f}")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # SECTION 2 — SEGMENT OVERVIEW & PROFILE
    # -------------------------------------------------------------------------
    st.header("👥 Segment Overview")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        # Donut Chart for Segments
        segment_counts = df['SegmentName'].value_counts().reset_index()
        segment_counts.columns = ['SegmentName', 'Count']
        fig_donut = px.pie(segment_counts, values='Count', names='SegmentName', hole=0.5, 
                           title="Customer Distribution by Segment",
                           color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with col_b:
        st.markdown("### Segment Profiles")
        st.dataframe(summary.drop(columns=['Cluster'] if 'Cluster' in summary.columns else []), use_container_width=True)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # SECTION 4 — CUSTOMER BEHAVIOR & SECTION 9 - PCA
    # -------------------------------------------------------------------------
    st.header("🧠 Customer Behavior Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Income vs Spending", "Frequency vs Spending", "Recency vs Total Amount", "PCA Cluster View"])
    
    with tab1:
        fig1 = px.scatter(filtered_df, x='AnnualIncome', y='SpendingScore', color='SegmentName',
                          title="Annual Income vs Spending Score",
                          hover_data=['Age', 'Gender', 'CustomerID'])
        st.plotly_chart(fig1, use_container_width=True)
        
    with tab2:
        fig2 = px.scatter(filtered_df, x='PurchaseFrequency', y='SpendingScore', color='SegmentName',
                          title="Purchase Frequency vs Spending Score",
                          hover_data=['Age', 'Gender', 'CustomerID'])
        st.plotly_chart(fig2, use_container_width=True)
        
    with tab3:
        fig3 = px.scatter(filtered_df, x='Recency', y='TotalPurchaseAmount', color='SegmentName',
                          title="Recency vs Total Purchase Amount",
                          hover_data=['Age', 'Gender', 'CustomerID'])
        st.plotly_chart(fig3, use_container_width=True)
        
    with tab4:
        if 'PC1' in filtered_df.columns and 'PC2' in filtered_df.columns:
            fig4 = px.scatter(filtered_df, x='PC1', y='PC2', color='SegmentName',
                              title="2D PCA Cluster Visualization",
                              hover_data=['Age', 'Gender', 'CustomerID'])
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.warning("PCA coordinates (PC1, PC2) not found in dataset. Ensure the clustering script includes PCA.")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # SECTION 5 & 6 & 10 — SEGMENT DETAILS & PRODUCT PREFERENCES & BUSINESS RECS
    # -------------------------------------------------------------------------
    st.header("🎯 Segment Deep Dive")
    
    deep_dive_segment = st.selectbox("Select Segment for Deep Dive:", list(df['SegmentName'].unique()))
    segment_data = df[df['SegmentName'] == deep_dive_segment]
    
    col_x, col_y = st.columns([1, 1])
    
    with col_x:
        st.subheader(f"Product Preferences: {deep_dive_segment}")
        prod_pref = segment_data['ProductCategory'].value_counts().reset_index()
        prod_pref.columns = ['Category', 'Count']
        fig_prod = px.bar(prod_pref, x='Category', y='Count', color='Category', 
                          title="Top Product Categories")
        st.plotly_chart(fig_prod, use_container_width=True)
        
    with col_y:
        st.subheader("💡 Recommended Business Actions")
        if deep_dive_segment == "High-Value Customers":
            st.success("""
            **Characteristics:** High spending, high income.\n
            **Business Value:** Core revenue generators.\n
            **Marketing Strategy:** Premium loyalty program, exclusive early access to new products.\n
            **Retention Strategy:** VIP customer service.\n
            **Offers:** Exclusive high-end product bundles.
            """)
        elif deep_dive_segment == "Budget Customers":
            st.info("""
            **Characteristics:** Lower spending, lower income.\n
            **Business Value:** Volume drivers.\n
            **Marketing Strategy:** Discount-driven marketing, bulk deals.\n
            **Retention Strategy:** Loyalty points for frequent small purchases.\n
            **Offers:** Flash sales, clearance discounts.
            """)
        elif deep_dive_segment == "At-Risk / Older Customers":
            st.warning("""
            **Characteristics:** High recency (haven't bought recently), low spending.\n
            **Business Value:** Churn risk, historical value.\n
            **Marketing Strategy:** Win-back campaigns, personalized check-ins.\n
            **Retention Strategy:** Re-engagement emails with special incentives.\n
            **Offers:** "We miss you" large discount codes.
            """)
        elif deep_dive_segment == "Young High-Spenders":
            st.error("""
            **Characteristics:** High spending, lower income, young.\n
            **Business Value:** Trendsetters, high engagement.\n
            **Marketing Strategy:** Social media campaigns, influencer marketing.\n
            **Retention Strategy:** Gamified loyalty apps.\n
            **Offers:** Trendy product drops, referral bonuses.
            """)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # SECTION 7 — CUSTOMER SEARCH
    # -------------------------------------------------------------------------
    st.header("🔍 Customer Search")
    search_query = st.text_input("Search by Customer ID:")
    if search_query:
        search_result = df[df['CustomerID'].str.contains(search_query, case=False, na=False)]
        st.dataframe(search_result)
    else:
        with st.expander("View Filtered Customer Data"):
            st.dataframe(filtered_df)

    # -------------------------------------------------------------------------
    # SECTION 11 — DOWNLOAD RESULTS
    # -------------------------------------------------------------------------
    st.sidebar.markdown("---")
    st.sidebar.header("📥 Download Data")
    
    @st.cache_data
    def convert_df(df):
        return df.to_csv(index=False).encode('utf-8')

    csv_data = convert_df(df)
    st.sidebar.download_button(
        label="Download Segmented Customers CSV",
        data=csv_data,
        file_name='segmented_customers.csv',
        mime='text/csv',
    )
    
    csv_summary = convert_df(summary)
    st.sidebar.download_button(
        label="Download Cluster Summary CSV",
        data=csv_summary,
        file_name='cluster_summary.csv',
        mime='text/csv',
    )

