import plotly.express as px

def sales_trend_chart(by_year_df):
    fig = px.line(by_year_df, x="Year", y="TotalSales", markers=True, title="Sales Trend Over Time")
    return fig

def product_bar_chart(by_product_df):
    fig = px.bar(by_product_df, x="Product", y="TotalSales", title="Total Sales by Product")
    return fig

def region_bar_chart(by_region_df):
    fig = px.bar(by_region_df, x="Region", y="TotalSales", title="Total Sales by Region")
    return fig

def satisfaction_product_chart(sat_prod_df):
    fig = px.bar(sat_prod_df, x="Product", y="AvgSatisfaction", title="Avg Satisfaction by Product")
    return fig

def satisfaction_region_chart(sat_reg_df):
    fig = px.bar(sat_reg_df, x="Region", y="AvgSatisfaction", title="Avg Satisfaction by Region")
    return fig
