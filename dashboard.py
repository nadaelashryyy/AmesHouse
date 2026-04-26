import dash
from dash import dcc, html, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import dash_bootstrap_components as dbc

# -----------------------------
# CREATE SAMPLE DATA
# -----------------------------
print("Creating sample data...")
np.random.seed(42)
n_samples = 800

# Create realistic housing data
df = pd.DataFrame({
    'SalePrice': np.random.normal(250000, 80000, n_samples),
    'Overall Qual': np.random.randint(3, 11, n_samples),
    'Gr Liv Area': np.random.normal(1600, 500, n_samples),
    'Year Built': np.random.randint(1950, 2011, n_samples),
    'Bedroom AbvGr': np.random.randint(2, 6, n_samples),
    'Full Bath': np.random.randint(1, 4, n_samples),
    'Lot Area': np.random.normal(8000, 3000, n_samples),
    'House_Age': np.random.randint(5, 70, n_samples)
})

# Make data more realistic
df['SalePrice'] = df['SalePrice'].abs() + 50000
df['SalePrice'] = df['SalePrice'] * (1 + (df['Overall Qual'] - 5) * 0.1)
df['Gr Liv Area'] = df['Gr Liv Area'].abs() + 600
df['Lot Area'] = df['Lot Area'].abs() + 2000

# Add neighborhoods
neighborhoods = ['College Creek', 'Old Town', 'Edwards', 'Somerset', 
                 'Northridge Heights', 'Gilbert', 'Sawyer', 'Northwest Ames',
                 'Briardale', 'Blueste', 'Mitchell', 'Bloomington Heights']
df['Neighborhood'] = np.random.choice(neighborhoods, n_samples)

# Add seasons
seasons = ['Spring', 'Summer', 'Fall', 'Winter']
df['Sale Season'] = np.random.choice(seasons, n_samples)

print(f"Created {len(df)} housing records")

# -----------------------------
# Initialize App
# -----------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = "Housing Analytics"

# Colors
colors = ['#FF69B4', '#FF1493', '#DB7093', '#C71585', '#8B008B']
bg_color = '#1e1e1e'
card_bg = '#2d2d2d'

# -----------------------------
# LAYOUT WITH WORKING TABS
# -----------------------------
app.layout = dbc.Container([
    
    # Header
    dbc.Row([
        dbc.Col(html.H1("🏠 Housing Analytics Dashboard", 
                       className="text-center mb-4",
                       style={'color': colors[0], 'fontSize': '2.2rem'}), width=12)
    ]),
    
    # Main row with tabs on left, content on right
    dbc.Row([
        # LEFT COLUMN - TABS STACKED
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("📊 ANALYTICS TABS", 
                             style={'color': colors[0], 'fontWeight': 'bold'}),
                dbc.CardBody([
                    dbc.Nav([
                        dbc.NavLink("🏠 Overview", href="#", id="tab-1", 
                                   active=True, className="mb-2"),
                        dbc.NavLink("💰 Market", href="#", id="tab-2", 
                                   className="mb-2"),
                        dbc.NavLink("🏘️ Neighborhoods", href="#", id="tab-3", 
                                   className="mb-2"),
                        dbc.NavLink("🔎 Explorer", href="#", id="tab-4", 
                                   className="mb-2"),
                        dbc.NavLink("📈 Trends", href="#", id="tab-5", 
                                   className="mb-2"),
                    ], vertical=True, pills=True)
                ])
            ], color="dark")
        ], width=2),
        
        # RIGHT COLUMN - CONTENT AREA
        dbc.Col([
            html.Div(id='tab-content', style={'width': '100%'})
        ], width=10)
    ])
    
], fluid=True, style={'backgroundColor': bg_color, 'padding': '20px'})

# -----------------------------
# SIMPLE TAB SWITCHING CALLBACK
# -----------------------------
@callback(
    Output('tab-content', 'children'),
    [Input('tab-1', 'n_clicks'),
     Input('tab-2', 'n_clicks'),
     Input('tab-3', 'n_clicks'),
     Input('tab-4', 'n_clicks'),
     Input('tab-5', 'n_clicks')]
)
def switch_tab(tab1_clicks, tab2_clicks, tab3_clicks, tab4_clicks, tab5_clicks):
    # Get which tab was clicked
    ctx = dash.callback_context
    if not ctx.triggered:
        return create_overview_tab()
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'tab-2':
        return create_market_tab()
    elif button_id == 'tab-3':
        return create_neighborhood_tab()
    elif button_id == 'tab-4':
        return create_explorer_tab()
    elif button_id == 'tab-5':
        return create_trends_tab()
    else:
        return create_overview_tab()

# -----------------------------
# UPDATE ACTIVE TAB STYLING
# -----------------------------
@callback(
    [Output('tab-1', 'active'),
     Output('tab-2', 'active'),
     Output('tab-3', 'active'),
     Output('tab-4', 'active'),
     Output('tab-5', 'active')],
    [Input('tab-1', 'n_clicks'),
     Input('tab-2', 'n_clicks'),
     Input('tab-3', 'n_clicks'),
     Input('tab-4', 'n_clicks'),
     Input('tab-5', 'n_clicks')]
)
def set_active_tab(tab1_clicks, tab2_clicks, tab3_clicks, tab4_clicks, tab5_clicks):
    ctx = dash.callback_context
    if not ctx.triggered:
        return True, False, False, False, False
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    return (button_id == 'tab-1', button_id == 'tab-2', 
            button_id == 'tab-3', button_id == 'tab-4', 
            button_id == 'tab-5')

# -----------------------------
# TAB 1: OVERVIEW
# -----------------------------
def create_overview_tab():
    return dbc.Container([
        # KPI Cards
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5("Total Houses", className="text-center"),
                    html.H3(f"{len(df):,}", className="text-center", style={'color': colors[0]})
                ])
            ], color="dark"), width=3),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5("Avg Price", className="text-center"),
                    html.H3(f"${df['SalePrice'].mean():,.0f}", className="text-center", style={'color': colors[1]})
                ])
            ], color="dark"), width=3),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5("Avg Quality", className="text-center"),
                    html.H3(f"{df['Overall Qual'].mean():.1f}/10", className="text-center", style={'color': colors[2]})
                ])
            ], color="dark"), width=3),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5("Avg Living Area", className="text-center"),
                    html.H3(f"{df['Gr Liv Area'].mean():.0f} sq ft", className="text-center", style={'color': colors[3]})
                ])
            ], color="dark"), width=3)
        ], className="mb-4"),
        
        # Charts
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📊 Price Distribution", style={'color': colors[0]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.histogram(df, x='SalePrice', nbins=40,
                                           color_discrete_sequence=[colors[0]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg, 
                                      plot_bgcolor=card_bg, showlegend=False,
                                      xaxis_title="Sale Price ($)", yaxis_title="Count",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("⭐ Quality Distribution", style={'color': colors[1]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.bar(x=df['Overall Qual'].value_counts().sort_index().index,
                                     y=df['Overall Qual'].value_counts().sort_index().values,
                                     color_discrete_sequence=[colors[1]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="Quality", 
                                      yaxis_title="Count", showlegend=False,
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📈 Price vs Living Area", style={'color': colors[2]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.scatter(df.sample(300), x='Gr Liv Area', y='SalePrice',
                                         color='Overall Qual', opacity=0.7,
                                         color_continuous_scale=[colors[0], colors[1], colors[2]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="Living Area (sq ft)",
                                      yaxis_title="Sale Price ($)",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=12)
        ])
    ])

# -----------------------------
# TAB 2: MARKET
# -----------------------------
def create_market_tab():
    # Price by bedrooms
    bedroom_stats = df.groupby('Bedroom AbvGr')['SalePrice'].agg(['mean', 'count']).reset_index()
    
    # Price by quality
    quality_stats = df.groupby('Overall Qual')['SalePrice'].mean().reset_index()
    
    # Seasonal prices
    seasonal = df.groupby('Sale Season')['SalePrice'].mean().reset_index()
    
    return dbc.Container([
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("💰 Price by Bedrooms", style={'color': colors[0]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.bar(bedroom_stats, x='Bedroom AbvGr', y='mean',
                                     text='count', color='mean',
                                     color_continuous_scale=[colors[0], colors[1], colors[2]],
                                     labels={'mean': 'Avg Price', 'Bedroom AbvGr': 'Bedrooms'})
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, showlegend=False,
                                      margin=dict(l=40, r=40, t=40, b=40))
                        .update_traces(texttemplate='%{text} houses', textposition='outside')
                    )
                ])
            ], color="dark"), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("⭐ Price by Quality", style={'color': colors[1]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.line(quality_stats, x='Overall Qual', y='SalePrice',
                                      markers=True, color_discrete_sequence=[colors[1]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="Quality Rating",
                                      yaxis_title="Avg Sale Price ($)",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📅 Seasonal Prices", style={'color': colors[2]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.bar(seasonal, x='Sale Season', y='SalePrice',
                                     color='SalePrice', color_continuous_scale=[colors[0], colors[2]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="Season",
                                      yaxis_title="Avg Sale Price ($)",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=12)
        ])
    ])

# -----------------------------
# TAB 3: NEIGHBORHOODS
# -----------------------------
def create_neighborhood_tab():
    # Top neighborhoods by price
    nb_price = df.groupby('Neighborhood')['SalePrice'].mean().sort_values(ascending=False).head(10).reset_index()
    
    # Neighborhood quality
    nb_quality = df.groupby('Neighborhood')['Overall Qual'].mean().sort_values(ascending=False).head(10).reset_index()
    
    return dbc.Container([
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("🏆 Most Expensive Neighborhoods", style={'color': colors[0]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.bar(nb_price, x='Neighborhood', y='SalePrice',
                                     color='SalePrice', color_continuous_scale=[colors[0], colors[1], colors[2]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_tickangle=-45,
                                      xaxis_title="", yaxis_title="Avg Price ($)",
                                      margin=dict(l=40, r=40, t=40, b=80))
                    )
                ])
            ], color="dark"), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("🏆 Highest Quality Neighborhoods", style={'color': colors[1]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.bar(nb_quality, x='Neighborhood', y='Overall Qual',
                                     color='Overall Qual', color_continuous_scale=[colors[1], colors[2]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_tickangle=-45,
                                      xaxis_title="", yaxis_title="Avg Quality (1-10)",
                                      margin=dict(l=40, r=40, t=40, b=80))
                    )
                ])
            ], color="dark"), width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📊 Neighborhood Details", style={'color': colors[2]}),
                dbc.CardBody([
                    html.Label("Select Neighborhood:", style={'color': 'white'}),
                    dcc.Dropdown(
                        id='nb-dropdown',
                        options=[{'label': nb, 'value': nb} for nb in df['Neighborhood'].unique()[:10]],
                        value=df['Neighborhood'].unique()[0],
                        style={'color': 'black', 'marginBottom': '15px'}
                    ),
                    dcc.Graph(id='nb-detail-chart')
                ])
            ], color="dark"), width=12)
        ])
    ])

# -----------------------------
# TAB 4: EXPLORER
# -----------------------------
def create_explorer_tab():
    return dbc.Container([
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("🎯 Filters", style={'color': colors[0]}),
                dbc.CardBody([
                    html.Label("Quality Range:", style={'color': 'white'}),
                    dcc.RangeSlider(
                        id='exp-quality',
                        min=1, max=10, step=1,
                        value=[3, 9],
                        marks={i: str(i) for i in range(1, 11)},
                        tooltip={"placement": "bottom", "always_visible": True}
                    ),
                    html.Label("Price Range ($):", style={'color': 'white', 'marginTop': '20px'}),
                    dcc.RangeSlider(
                        id='exp-price',
                        min=0, max=500000, step=50000,
                        value=[50000, 400000],
                        marks={0: '$0', 100000: '$100k', 200000: '$200k', 
                               300000: '$300k', 400000: '$400k', 500000: '$500k'},
                        tooltip={"placement": "bottom", "always_visible": True}
                    ),
                    html.Div(id='exp-stats', className="mt-4 p-3", 
                            style={'backgroundColor': card_bg, 'borderRadius': '5px'})
                ])
            ], color="dark"), width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📈 Filtered Results", style={'color': colors[1]}),
                dbc.CardBody([
                    dcc.Graph(id='exp-chart', style={'height': '450px'})
                ])
            ], color="dark"), width=12)
        ])
    ])

# -----------------------------
# TAB 5: TRENDS
# -----------------------------
def create_trends_tab():
    # Price trend by year
    yearly = df.groupby('Year Built')['SalePrice'].mean().reset_index()
    yearly = yearly[yearly['Year Built'] > 1960]
    
    # Age vs Price
    df['Age Group'] = pd.cut(df['House_Age'], bins=[0, 10, 20, 30, 40, 100], 
                             labels=['0-10', '11-20', '21-30', '31-40', '40+'])
    age_price = df.groupby('Age Group')['SalePrice'].mean().reset_index()
    
    return dbc.Container([
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📈 Price Trend by Year Built", style={'color': colors[0]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.line(yearly, x='Year Built', y='SalePrice',
                                      markers=True, color_discrete_sequence=[colors[0]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="Year Built",
                                      yaxis_title="Avg Sale Price ($)",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("📊 Price by House Age", style={'color': colors[1]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.bar(age_price, x='Age Group', y='SalePrice',
                                     color='SalePrice', color_continuous_scale=[colors[1], colors[2]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="House Age (years)",
                                      yaxis_title="Avg Sale Price ($)",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("📏 Living Area Trend by Year", style={'color': colors[2]}),
                dbc.CardBody([
                    dcc.Graph(
                        figure=px.scatter(df, x='Year Built', y='Gr Liv Area',
                                         color='SalePrice', opacity=0.6,
                                         color_continuous_scale=[colors[0], colors[1], colors[2]])
                        .update_layout(template='plotly_dark', paper_bgcolor=card_bg,
                                      plot_bgcolor=card_bg, xaxis_title="Year Built",
                                      yaxis_title="Living Area (sq ft)",
                                      margin=dict(l=40, r=40, t=40, b=40))
                    )
                ])
            ], color="dark"), width=12)
        ])
    ])

# -----------------------------
# ADDITIONAL CALLBACKS
# -----------------------------

# Neighborhood detail callback
@callback(
    Output('nb-detail-chart', 'figure'),
    Input('nb-dropdown', 'value')
)
def update_nb_detail(neighborhood):
    if not neighborhood:
        return go.Figure()
    
    nb_data = df[df['Neighborhood'] == neighborhood]
    
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=('Price Distribution', 'Quality Distribution'))
    
    fig.add_trace(
        go.Histogram(x=nb_data['SalePrice'], marker_color=colors[0], name='Price'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Box(y=nb_data['Overall Qual'], marker_color=colors[1], name='Quality'),
        row=1, col=2
    )
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor=card_bg,
        plot_bgcolor=card_bg,
        showlegend=False,
        height=350,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    fig.update_xaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Quality", row=1, col=2)
    fig.update_yaxes(title_text="", row=1, col=2)
    
    return fig

# Explorer callbacks
@callback(
    [Output('exp-stats', 'children'),
     Output('exp-chart', 'figure')],
    [Input('exp-quality', 'value'),
     Input('exp-price', 'value')]
)
def update_explorer(quality, price):
    filtered = df[
        (df['Overall Qual'] >= quality[0]) &
        (df['Overall Qual'] <= quality[1]) &
        (df['SalePrice'] >= price[0]) &
        (df['SalePrice'] <= price[1])
    ]
    
    stats = html.Div([
        html.H5(f"📊 Houses: {len(filtered)}", style={'color': colors[0]}),
        html.H5(f"💰 Avg Price: ${filtered['SalePrice'].mean():,.0f}", style={'color': colors[1]}),
        html.H5(f"⭐ Avg Quality: {filtered['Overall Qual'].mean():.1f}", style={'color': colors[2]})
    ])
    
    if len(filtered) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No houses match filters", 
                          xref="paper", yref="paper", x=0.5, y=0.5,
                          font=dict(size=16, color='white'))
    else:
        fig = px.scatter(filtered.sample(min(200, len(filtered))), 
                        x='Gr Liv Area', y='SalePrice',
                        color='Overall Qual', opacity=0.7,
                        color_continuous_scale=[colors[0], colors[1], colors[2]])
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor=card_bg,
        plot_bgcolor=card_bg,
        xaxis_title="Living Area (sq ft)",
        yaxis_title="Sale Price ($)",
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    return stats, fig

# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🏠 HOUSING ANALYTICS DASHBOARD")
    print("="*60)
    print("📊 5 Tabs with working navigation:")
    print("   • Overview - Key metrics and distributions")
    print("   • Market - Price by bedrooms, quality, season")
    print("   • Neighborhoods - Top neighborhoods and details")
    print("   • Explorer - Interactive filtering")
    print("   • Trends - Price trends over time")
    print("="*60)
    print("🚀 Starting server...")
    print("📱 Open http://localhost:8050 in your browser")
    print("="*60 + "\n")
    
    app.run(debug=False, port=8050)