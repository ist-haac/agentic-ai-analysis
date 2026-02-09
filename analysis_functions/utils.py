"""
Utility functions for processing user timeline data and questionnaire responses.

This module provides functions for extracting and analyzing user interaction data
from experimental logs. Functions handle various aspects of data processing including:

    - Retrieving user conditions and scenarios
    - Calculating time differences between events
    - Processing questionnaire responses into normalized formats
    - Extracting and validating free-text answers

Each function is designed to work with standardized data structures from the
experimental logging system, particularly with Timeline and LogEvent objects from logs package.
"""

import pandas as pd
from statistics import mean
from analysis_functions.logs import LogEvent, Timeline, AnswersEvent
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


#
# User study phases
#
all_phases = [
    'introduction',
    'before-interface',
    'desirability-of-control',
    'tia-pre-task',
    'sys-instruction',
    'interface',
    'tia-post-task',
    'nasa-tlx',
    'free-text',
    'grid-questionnaire',
    'end',
]

#
# Names of user study questionnaires
#
quest_names = [
    'desirability_of_control',
    'tia_pre_task',
    'tia_post_task',
    'tlx_questionnaire',
    'grid_questionnaire'
]

#
# Phases of user study questionnaires
#
quest_phases = [
    'desirability-of-control',
    'tia-pre-task',
    'tia-post-task',
    'nasa-tlx',
    'grid-questionnaire',
    'free-text',
]

#
# Likert scale mapping (from str to int)
#
to_likert_scale = {
    'Strongly Disagree' : 1,
    'Disagree': 2,
    'Neither Agree nor Disagree' : 3,
    'Agree' : 4,
    'Strongly Agree' : 5
}

#
# Pre-task questionnaires
#
pre_task_names = [
    'desirability_of_control',
    'tia_pre_task'
]

#
# Scores mapping for each questionnaires
#
scores_map = {
    'desirability_of_control' : {
        1: {'invert': False},
        2: {'invert': False},
        3: {'invert': False},
        4: {'invert': False},
        5: {'invert': False},
        6: {'invert': False},
        7: {'invert': True},
        8: {'invert': False},
        9: {'invert': False},
        10: {'invert': True},
        11: {'invert': False},
        12: {'invert': False},
        13: {'invert': False},
        14: {'invert': False},
        15: {'invert': False},
        16: {'invert': True},
        17: {'invert': False},
        18: {'invert': False},
        19: {'invert': True},
        20: {'invert': True},
    },
    'tia_pre_task' : {
        1: {'invert': True},
        2: {'invert': False},
        3: {'invert': False},
    },
    'tia_post_task' : {
        1: {'invert': False, 'aggr' : 'reliability_competence'},
        2: {'invert': False, 'aggr' : 'reliability_competence'},
        3: {'invert': True, 'aggr' : 'reliability_competence'},
        4: {'invert': False, 'aggr' : 'reliability_competence'},
        5: {'invert': True, 'aggr' : 'reliability_competence'},
        6: {'invert': False, 'aggr' : 'reliability_competence'},
        7: {'invert': False, 'aggr' : 'understanding_predictability'},
        8: {'invert': True, 'aggr' : 'understanding_predictability'},
        9: {'invert': False, 'aggr' : 'understanding_predictability'},
        10: {'invert': True, 'aggr' : 'understanding_predictability'},
        11: {'invert': False, 'aggr' : 'familiarity'},
        12: {'invert': False, 'aggr' : 'familiarity'},
        13: {'invert': False, 'aggr' : 'intention_of_developers'},
        14: {'invert': False, 'aggr' : 'intention_of_developers'},
        15: {'invert': False, 'aggr' : 'trust_in_automation'},
        16: {'invert': False, 'aggr' : 'trust_in_automation'},
    }
}

#
# Useful log names
#
log_start = 'study_started'
log_end = 'study_ended'
log_phase = 'phase_change'



def get_user_condition(dataframe: pd.DataFrame, uid: float):
    """
    Retrieves the condition assigned to a specific user from the provided dataframe.

    Parameters:
        dataframe (pd.DataFrame): The dataframe containing user data and assigned conditions
        uid (float): The unique identifier of the user to query

    Returns:
        The assigned condition value for the specified user if found, None otherwise
    """
    row = dataframe.loc[dataframe['user_id'] == uid, 'assigned_condition']
    return row.iloc[0].item() if not row.empty else None



def get_user_scenario(dataframe: pd.DataFrame, uid: float):
    """
    Retrieves the scenario assigned to a specific user from the provided dataframe.

    Parameters:
        dataframe (pd.DataFrame): The dataframe containing user data and scenario assignments
        uid (float): The unique identifier of the user to query

    Returns:
        A tuple containing (job, assigned_scenarios) for the specified user, or None if user not found
    """
    user_row = dataframe.loc[dataframe['user_id'] == uid]

    if user_row.empty:
        return None

    job = user_row['job'].iloc[0]
    assigned_scenarios = int(user_row['assigned_scenario'].iloc[0])

    return job, assigned_scenarios



def timestamp_diff(e1: LogEvent, e2: LogEvent):
    """
    Calculates the time difference between two log events.

    Parameters:
        e1 (LogEvent): The first log event
        e2 (LogEvent): The second log event

    Returns:
        float: The time difference in seconds between the timestamps of e1 and e2
    """
    return (e1.timestamp - e2.timestamp).total_seconds()



def get_questionnaires_duration(tml: Timeline, phases_logs: list[LogEvent], log_name=log_phase):
    """
    Calculates the duration spent by a user on each questionnaire phase.

    Parameters:
        tml (Timeline): The user's timeline of events
        phases_logs (list[LogEvent]): List of phase change log events
        log_name (str, optional): The name of the log event to search for. Defaults to 'phase_change'

    Returns:
        dict: A dictionary mapping questionnaire phases to their durations in seconds
    """
    return {
        e.log_information['to']: timestamp_diff(tml.get_next_log_after_event(log_name, e), e)
        for e in phases_logs if e.log_information['to'] in quest_phases
    }



def get_questionnaires_results(answer_events: list[AnswersEvent]):
    """
    Extracts questionnaire responses from user answer events.

    Parameters:
        answer_events (list[AnswersEvent]): List of events containing user questionnaire answers

    Returns:
        dict: A dictionary mapping questionnaire names to their normalized response values,
              converting text responses to numeric values using the Likert scale mapping
    """
    return {
        ae.event_name : [to_likert_scale[str(a)] if str(a) in to_likert_scale.keys() else int(a['percentage'])
                         for _, a in ae.answers.items()]
        for ae in answer_events if ae.event_name not in ['freeTextAnswers']
    }



def get_free_text_answers(answer_events: list[AnswersEvent]):
    """
    Extracts free-text responses from answer events, applying minimal validation.

    Parameters:
        answer_events (list[AnswersEvent]): List containing free text response events

    Returns:
        tuple: A tuple containing two elements (first answer, second answer),
               where answers shorter than 5 characters are replaced with None
    """
    return (answer_events[0].answers[0] if len(answer_events[0].answers[0].strip()) > 5 else None,
            answer_events[0].answers[1] if len(answer_events[0].answers[1].strip()) > 5 else None)



def fix_pre_task_questionnaire(to_fix: dict[int, dict[str, list[list[int]]]], u_cond: int):
    """
    Reorganizes questionnaire data to correct the structure of combined questionnaires.

    This function separates responses that were initially combined for visibility purposes.
    It redistributes the first 9 questions from the 'tia_pre_task' questionnaire to the
    'desirability_of_control' questionnaire, leaving only the final 3 questions in the
    'tia_pre_task' dataset.

    Parameters:
        to_fix (dict[int, dict[str, list[list[int]]]]): Nested dictionary containing
                questionnaire response data organized by condition and questionnaire type
        u_cond (int): The user condition identifier for which to perform the correction

    Note: IN-PLACE update
    """
    tia_pre_task = to_fix[u_cond]['tia_pre_task'][-1]
    to_fix[u_cond]['desirability_of_control'][-1].extend(tia_pre_task[:-3])
    to_fix[u_cond]['tia_pre_task'][-1] = (tia_pre_task[-3:])



def reverse_score(score : int, max_score : int = 5):
    """
    Reverses a score value on a Likert scale.

    Parameters:
        score (int): The original score to be reversed
        max_score (int, optional): The maximum possible score on the scale. Defaults to 5

    Returns:
        int: The reversed score value, calculated as (max_score - score + 1)
    """
    return max_score - score + 1


def get_user_score(scores : list[int], score_name : str):
    """
    Calculates a user's average score for a specific questionnaire, applying score inversion where needed.

    Parameters:
        scores (list[int]): List of individual question scores for the user
        score_name (str): The name of the questionnaire or scoring metric

    Returns:
        float: The mean score across all questions, with appropriate score inversion
               applied according to the questionnaire's scoring rule
    """
    return mean(reverse_score(s) if scores_map[score_name][i+1]['invert'] else s for i, s in enumerate(scores))



def get_aggregation_score(scores : list[list[int]], score_name : str):
    """
    Calculates the aggregated scores for multiple users on a specific questionnaire.

    Parameters:
        scores (list[list[int]]): Nested list where each inner list contains
                                 scores for a single user across all questions
        score_name (str): The name of the questionnaire or scoring metric

    Returns:
        list[float]: A list containing the mean score for each user
    """
    return [get_user_score(user_score, score_name) for user_score in scores]



def tia_post_task_aggregation_score(scores : list[list[int]]):
    """
    Calculates aggregated scores for the post-task questionnaire, grouped by aggregation categories.

    This function processes scores from the 'tia_post_task' questionnaire, grouping questions
    by their predefined aggregation categories and calculating mean scores for each category.

    Parameters:
        scores (list[list[int]]): Nested list where each inner list contains
                                 scores for a single user across all questions

    Returns:
        dict: A dictionary mapping aggregation category names to lists of user scores,
              where each list contains the mean score for a user in that category
    """
    aggr = {a: [] for a in set([x['aggr'] for x in scores_map['tia_post_task'].values()])}

    for aggr_name in aggr:
        filtered_scores = [
            [user_scores[q_num - 1] for q_num, meta in scores_map['tia_post_task'].items()
             if meta.get('aggr') == aggr_name]
            for user_scores in scores
        ]
        aggr[aggr_name] = [get_user_score(user_scores, 'tia_post_task') for user_scores in filtered_scores]

    return aggr



#
#
# Demographic
#
#
def get_demographic_df(s:str):
    """
    Loads a demographic dataset from a CSV file.

    Parameters:
    -----------
    s : str
        The path of the CSV file to load.

    Returns:
    --------
    pandas.DataFrame
        A DataFrame containing the demographic data from the specified CSV file.
    """
    return pd.read_csv(s)



def age_analysis(csv_file):
    """
    Analyzes age demographics from a CSV file and prints a summary.

    This function reads age data, categorizes participants into age brackets,
    and calculates the percentage of participants in each bracket.

    Parameters:
    -----------
    csv_file : str, optional
        The path of the CSV file containing age data (default is 'age.csv').

    Returns:
    --------
    None
        The function prints a formatted summary of age demographics with percentages
        for each age bracket (18-25, 26-35, 36-45, and over 45 years).

    Notes:
    ------
    - Non-numeric age values (like 'CONSENT_REVOKED') are removed from the analysis.
    - Percentages are rounded to the nearest integer.
    """
    df = pd.read_csv(csv_file)
    # Clean the data - remove non-numeric age values like 'CONSENT_REVOKED'
    df = df[pd.to_numeric(df['Age'], errors='coerce').notna()]
    df['Age'] = pd.to_numeric(df['Age'])

    # Define age brackets
    age_brackets = {
        '18-25': (18, 25),
        '26-35': (26, 35),
        '36-45': (36, 45),
        'over 45': (46, float('inf'))
    }

    # Count participants in each age bracket
    total_participants = len(df)
    bracket_counts = {}

    for bracket, (min_age, max_age) in age_brackets.items():
        count = len(df[(df['Age'] >= min_age) & (df['Age'] <= max_age)])
        percentage = (count / total_participants) * 100
        bracket_counts[bracket] = round(percentage)

    out = f'''Age demographics indicated that:\n
        - {bracket_counts['18-25']}% of participants were between 18-25 years
        - {bracket_counts['26-35']}% between 26-35 years
        - {bracket_counts['36-45']}% between 36-45 years
        - {bracket_counts['over 45']}% over 45 years of age.
    '''
    print(out)



def ethnicity_analysis(csv_file):
    """
    Analyzes ethnicity demographics from a CSV file and prints a summary.

    This function reads ethnicity data, calculates the percentage of participants
    from each ethnic background, and presents the results in a formatted output.

    Parameters:
    -----------
    csv_file : str, optional
        The path of the CSV file containing ethnicity data (default is 'ethnicity.csv').

    Returns:
    --------
    None
        The function prints a formatted summary of ethnicity demographics with percentages
        for each ethnic group (White/Caucasian, Asian, Black/African, Hispanic/Latino,
        and multiracial or other).
    """
    df = pd.read_csv(csv_file)
    # Convert count to numeric
    df['count'] = pd.to_numeric(df['count'])

    # Calculate total participants (excluding CONSENT_REVOKED)
    valid_participants = df[df['Ethnicity simplified'] != 'CONSENT_REVOKED']['count'].sum()

    # Calculate percentages
    df['percentage'] = df['count'] / valid_participants * 100

    # Create the percentages in the desired order from the example
    percentages = []
    for ethnicity, output_name in [
        ('White', 'White/Caucasian'),
        ('Asian', 'Asian'),
        ('Black', 'Black/African'),
        ('Hispanic', 'Hispanic/Latino'),
        ('Mixed', 'multiracial or other')
    ]:
        if ethnicity in df['Ethnicity simplified'].values:
            pct = round(df[df['Ethnicity simplified'] == ethnicity]['percentage'].iloc[0])
            percentages.append(f"{pct}% as {output_name}")

    separator = "\n\t- "
    out = f'''The study included participants from various ethnic backgrounds, with:\n
    - {separator.join(percentages)}'''
    print(out)



def language_analysis(csv_file):
    """
    Analyzes language proficiency demographics from a CSV file and prints a summary.

    This function reads language data and presents the five most prevalent languages
    among participants with their respective percentages.

    Parameters:
    -----------
    csv_file : str, optional
        The path of the CSV file containing language data (default is 'language.csv').

    Returns:
    --------
    None
        The function prints a formatted summary of the five most prevalent languages
        among participants with percentages rounded to three decimal places.

    """
    df = pd.read_csv(csv_file)

    out = f"""
    The research study encompassed participants proficient in various languages. 
    The five most prevalent languages among the participants were as follows:\n
        - {'\n\t\t- '.join([f'{row['Language']} = {round(row['percentage'], 3)}%' for _, row in df.head().iterrows()])}
    """
    print(out)



# Create a mapping of countries to continents
continent_mapping = {
    # Africa
    'South Africa': 'Africa',
    'Nigeria': 'Africa',
    'Zimbabwe': 'Africa',
    'Kenya': 'Africa',
    'Ghana': 'Africa',

    # Europe
    'United Kingdom': 'Europe',
    'Poland': 'Europe',
    'Portugal': 'Europe',
    'Spain': 'Europe',
    'Hungary': 'Europe',
    'Italy': 'Europe',
    'Greece': 'Europe',
    'Ireland': 'Europe',
    'Germany': 'Europe',
    'Slovenia': 'Europe',
    'Croatia': 'Europe',
    'Czech Republic': 'Europe',
    'Estonia': 'Europe',
    'Austria': 'Europe',
    'Slovakia': 'Europe',
    'Belarus': 'Europe',
    'Romania': 'Europe',
    'Bulgaria': 'Europe',
    'Switzerland': 'Europe',
    'Serbia': 'Europe',
    'France': 'Europe',
    'Russian Federation': 'Europe',

    # North America
    'United States': 'North America',
    'Canada': 'North America',
    'Mexico': 'North America',
    'American Samoa': 'Oceania',  # Actually Oceania, not North America

    # South America
    'Chile': 'South America',
    'Brazil': 'South America',

    # Asia
    'Turkey': 'Asia',
    'Philippines': 'Asia',
    'India': 'Asia',
    'Korea': 'Asia',
    'Vietnam': 'Asia',
    'Cambodia': 'Asia',
    'China': 'Asia',
    'Pakistan': 'Asia',
    'Bangladesh': 'Asia',

    # Other/Unknown
    'CONSENT_REVOKED': 'Unknown'
}


def nationality_analysis(csv_file):
    """
    Analyzes language proficiency demographics from a CSV file and prints a summary.

    This function reads language data and presents the five most prevalent languages
    among participants with their respective percentages.

    Parameters:
    -----------
    csv_file : str, optional
        The path of the CSV file containing language data (default is 'language.csv').

    Returns:
    --------
    None
        The function prints a formatted summary of the five most prevalent languages
        among participants with percentages rounded to three decimal places.
    """
    df = pd.read_csv(csv_file)
    df['continent'] = df['Nationality'].map(continent_mapping)

    # Check if any countries don't have a mapping
    missing_mappings = df[df['continent'].isna()]['Nationality'].unique()
    if len(missing_mappings) > 0:
        print(f"Warning: Missing continent mappings for: {', '.join(missing_mappings)}")
        # For the purpose of this analysis, let's categorize unknown as 'Unknown'
        df['continent'].fillna('Unknown', inplace=True)

    # Calculate the total number of participants
    total_count = df['count'].sum()

    # Group by continent and calculate percentages
    continent_distribution = df.groupby('continent')['count'].sum()
    continent_percentages = (continent_distribution / total_count * 100).round(0).astype(int)

    # Sort continents by count in descending order
    continent_percentages = continent_percentages.sort_values(ascending=False)

    # Generate the output string
    output_parts = []
    for continent, percentage in continent_percentages.items():
        if continent != 'Unknown':  # Skip unknown in the output string
            output_parts.append(f"{continent} ({percentage}%)")

    out = f"""
    The study participants exhibited a diverse geographical distribution. 
    The breakdown of participants by continent was as follows:\n
    - {"\n\t- ".join(output_parts)}
    """
    print(out)

    return continent_percentages, continent_distribution




##############################################################################  
##############################################################################
##############################################################################
##############################################################################

# PLOTS functions

def nasa_tlx_plot(data):
    """
    Create a single plot with grouped box plots for NASA-TLX data.
    Each dimension (N1-N6) shows boxes for all three systems side by side.
    Parameters:
    data: List of 3 systems, each containing 6 dimensions of measurement data
    """
    # Create single subplot
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    # Color scheme for the three systems
    system_colors = ['lightblue', 'lightgreen', 'lightcoral']
    # Prepare data for grouped box plots
    # Reorganize data: group by dimension instead of by system
    grouped_data = []
    positions = []
    colors_for_boxes = []
    means_by_dimension = []
    
    # For each dimension (N1 through N6)
    for dim_idx in range(6):
        dimension_means = []
        # For each system (0, 1, 2)
        for sys_idx in range(3):
            grouped_data.append(data[sys_idx][dim_idx])
            # Position calculation: group dimensions with small gaps between systems
            position = dim_idx * 4 + sys_idx + 1  # 4 units per dimension group
            positions.append(position)
            colors_for_boxes.append(system_colors[sys_idx])
            dimension_means.append(np.mean(data[sys_idx][dim_idx]))
        means_by_dimension.append(dimension_means)
    
    # Create box plot with custom positions
    box = ax.boxplot(grouped_data, positions=positions, patch_artist=True,
                     widths=0.7, medianprops={'color': 'red', 'linewidth': 2})
    
    # Color the boxes
    for patch, color in zip(box['boxes'], colors_for_boxes):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Add connecting lines between means to show trends
    for dim_idx in range(6):
        means = means_by_dimension[dim_idx]
        x_positions = [dim_idx * 4 + sys_idx + 1 for sys_idx in range(3)]
        ax.plot(x_positions, means, 'k--', alpha=0.5, linewidth=1)
        
        # Add circles at mean points
        for sys_idx, (x_pos, mean_val) in enumerate(zip(x_positions, means)):
            ax.scatter(x_pos, mean_val, color='blue', s=50, zorder=5)
    
    # Set custom x-axis labels and ticks
    dimension_labels = [f'N{i+1}' for i in range(6)]
    # Position labels at the center of each group
    label_positions = [i * 4 + 2 for i in range(6)]  # Center of each group
    ax.set_xticks(label_positions)
    ax.set_xticklabels(dimension_labels, fontsize=13)
    
    # Add system legend
    legend_elements = [Patch(facecolor=system_colors[i], alpha=0.7, label=f'SYS{i}')
                      for i in range(3)]
    ax.legend(handles=legend_elements, loc='center', fontsize=16, bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_ylabel('NASA-TLX Questionnaire Results', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.3)
    

    for i, (pos, data_vals) in enumerate(zip(positions, grouped_data)):
        mean_val = np.mean(data_vals)
        std_val = np.std(data_vals)
        # Position text below the box plot
        y_min = ax.get_ylim()[0]
        text_y = y_min + (ax.get_ylim()[1] - y_min) * 0.02  # 2% from bottom
        ax.text(pos, -21, f'Mean:\n{mean_val:.2f}\n({std_val:.2f})',
                horizontalalignment='center', size='large',
                color='blue', weight='normal')
    
    plt.tight_layout()
    plt.savefig("nasa-tlx-v2-focus.pdf", format="pdf", bbox_inches="tight", dpi=300)
    plt.show()


def grid_questionnaire_plot(data):
    """
    Create a single plot with grouped box plots for Grid questionnaire data.
    Each question (Q1-Q3) shows boxes for both systems side by side.
    Parameters:
    data: List of 2 systems, each containing 3 questions of measurement data
    """
    # Create single subplot
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    
    # Color scheme for the two systems
    system_colors = ['lightblue', 'lightgreen']
    
    # Prepare data for grouped box plots
    grouped_data = []
    positions = []
    colors_for_boxes = []
    means_by_question = []
    
    # For each question (Q1 through Q3)
    for q_idx in range(3):
        question_means = []
        # For each system (0, 1)
        for sys_idx in range(2):
            grouped_data.append(data[sys_idx][q_idx])
            # Position calculation: group questions with small gaps between systems
            position = q_idx * 3 + sys_idx + 1  # 3 units per question group
            positions.append(position)
            colors_for_boxes.append(system_colors[sys_idx])
            question_means.append(np.mean(data[sys_idx][q_idx]))
        means_by_question.append(question_means)
    
    # Create box plot with custom positions
    box = ax.boxplot(grouped_data, positions=positions, patch_artist=True,
                     widths=0.7, medianprops={'color': 'red', 'linewidth': 2})
    
    # Color the boxes
    for patch, color in zip(box['boxes'], colors_for_boxes):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Add connecting lines between means to show trends
    for q_idx in range(3):
        means = means_by_question[q_idx]
        x_positions = [q_idx * 3 + sys_idx + 1 for sys_idx in range(2)]
        ax.plot(x_positions, means, 'k--', alpha=0.5, linewidth=1)
        
        # Add circles at mean points
        for sys_idx, (x_pos, mean_val) in enumerate(zip(x_positions, means)):
            ax.scatter(x_pos, mean_val, color='blue', s=50, zorder=5)
    
    # Set custom x-axis labels and ticks
    question_labels = [f'Q{i+1}' for i in range(3)]
    # Position labels at the center of each group
    label_positions = [i * 3 + 1.5 for i in range(3)]  # Center of each group
    ax.set_xticks(label_positions)
    ax.set_xticklabels(question_labels, fontsize=12, weight='bold')
    
    # Add system legend
    legend_elements = [Patch(facecolor=system_colors[i], alpha=0.7, label=f'SYS{i+1}')
                      for i in range(2)]
    ax.legend(handles=legend_elements, loc='center', fontsize=12, bbox_to_anchor=(0.5, -0.3), ncol=2)
    
    # Set title and labels
    ax.set_ylabel('Questionnaire on Perceived Support', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Add mean values as text annotations
    for i, (pos, data_vals) in enumerate(zip(positions, grouped_data)):
        mean_val = np.mean(data_vals)
        std_val = np.std(data_vals)
        # Position text below the box plot
        y_min = ax.get_ylim()[0]
        text_y = y_min + (ax.get_ylim()[1] - y_min) * -0.2  # 2% from bottom
        ax.text(pos, text_y, f'Mean:\n{mean_val:.2f}\n({std_val:.2f})',
                horizontalalignment='center', size='large',
                color='blue', weight='normal')
    
    # Add subtle vertical separators between question groups
    for i in range(1, 3):
        separator_x = i * 3 - 0.5
        ax.axvline(x=separator_x, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig("grid-v2.pdf", format="pdf", bbox_inches="tight", dpi=300)
    plt.show()


def tia_plot(data, tia_keys=None):
    """
    Create a single plot with grouped box plots for TiA data.
    Each dimension shows boxes for all three systems side by side.
    Parameters:
    data: List of 3 systems, each containing 5 dimensions of measurement data
    tia_keys: List of 5 dimension names in the order they appear in the data
    """
    # Create single subplot
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    
    # Color scheme for the three systems (same as NASA-TLX)
    system_colors = ['lightblue', 'lightgreen', 'lightcoral']
    
    # Use provided tia_keys or default order
    if tia_keys is None:
        tia_keys = ['reliability_competence', 'understanding_predictability', 'familiarity', 'intention_of_developers', 'trust_in_automation']
    
    tia_keys_map = {
        'intention_of_developers' : 'Intention Of Developers',
        'trust_in_automation' : 'Trust In Automation',
        'familiarity' : 'Familiarity',
        'reliability_competence' : 'Reliability/Competence',
        'understanding_predictability' : 'Understanding/Predictability'
    }
    
    # Prepare data for grouped box plots
    grouped_data = []
    positions = []
    colors_for_boxes = []
    means_by_dimension = []
    
    # For each dimension (5 dimensions)
    for dim_idx in range(5):
        dimension_means = []
        # For each system (0, 1, 2)
        for sys_idx in range(3):
            grouped_data.append(data[sys_idx][dim_idx])
            # Position calculation: group dimensions with small gaps between systems
            position = dim_idx * 4 + sys_idx + 1  # 4 units per dimension group
            positions.append(position)
            colors_for_boxes.append(system_colors[sys_idx])  # Color by system
            dimension_means.append(np.mean(data[sys_idx][dim_idx]))
        means_by_dimension.append(dimension_means)
    
    # Create box plot with custom positions
    box = ax.boxplot(grouped_data, positions=positions, patch_artist=True,
                     widths=0.7, medianprops={'color': 'red', 'linewidth': 2})
    
    # Color the boxes by system
    for patch, color in zip(box['boxes'], colors_for_boxes):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Add connecting lines between means to show trends
    for dim_idx in range(5):
        means = means_by_dimension[dim_idx]
        x_positions = [dim_idx * 4 + sys_idx + 1 for sys_idx in range(3)]
        ax.plot(x_positions, means, 'k--', alpha=0.5, linewidth=1)
        
        # Add circles at mean points
        for sys_idx, (x_pos, mean_val) in enumerate(zip(x_positions, means)):
            ax.scatter(x_pos, mean_val, color='blue', s=50, zorder=5)
    
    # Set custom x-axis labels and ticks
    dimension_labels = [tia_keys_map[key] for key in tia_keys]
    # Position labels at the center of each group
    label_positions = [i * 4 + 2 for i in range(5)]  # Center of each group
    ax.set_xticks(label_positions)
    ax.set_xticklabels(dimension_labels, fontsize=14)
    
    # Add system legend (same as NASA-TLX)
    legend_elements = [Patch(facecolor=system_colors[i], alpha=0.7, label=f'SYS{i}')
                      for i in range(3)]
    ax.legend(handles=legend_elements, loc='center', fontsize=16, bbox_to_anchor=(0.5, -0.25), ncol=3)
    
    # Set title and labels
    ax.set_ylabel('Trust in Automation (TiA) Questionnaire Results', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Add mean values as text annotations
    for i, (pos, data_vals) in enumerate(zip(positions, grouped_data)):
        mean_val = np.mean(data_vals)
        std_val = np.std(data_vals)
        # Position text below the box plot
        y_min = ax.get_ylim()[0]
        text_y = y_min + (ax.get_ylim()[1] - y_min) * 0.02  # 2% from bottom
        ax.text(pos, 0.05, f'Mean:\n{mean_val:.2f}\n({std_val:.2f})',
                horizontalalignment='center', fontsize=14,
                color='blue', weight='normal')
    
    # Add subtle vertical separators between dimension groups
    for i in range(1, 5):
        separator_x = i * 4 - 0.5
        ax.axvline(x=separator_x, color='gray', linestyle=':', alpha=0.5)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    plt.savefig("tia-v2.pdf", format="pdf", bbox_inches="tight", dpi=300)
    plt.show()