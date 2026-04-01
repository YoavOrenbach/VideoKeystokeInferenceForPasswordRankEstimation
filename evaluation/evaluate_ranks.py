import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import math
import os
import pickle

# --- 1. CONFIGURATION FOR RESEARCH PLOTS ---
# Set style to be clean and suitable for papers (white background, grid)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = 'serif'  # Serif fonts (Times/Computer Modern) look more academic
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14


# --- HELPER: Convert Rank to Bits ---
def rank_to_bits(rank):
    return math.log2(rank)


def plot_passwords_strengths(users, videos, passwords, title, parent_dir_name, save_title, legend_loc="upper left", add_time=False, add_title=True, added_idx=0):
    prior_ranks = []
    video_ranks = []
    conflated_ranks = []
    all_passwords = []
    max_prior_bits = 0
    for pass_idx, (video, password) in enumerate(zip(videos, passwords)):
        for user in users:
            video_name = user + "_" + video
            data_path = os.path.join("data", parent_dir_name, video_name)
            ranks_path = os.path.join(data_path, "ranks", "ranks_map.pkl")
            if os.path.exists(ranks_path):
                with open(ranks_path, 'rb') as file:
                    ranks_map = pickle.load(file)
                prior_bits = rank_to_bits(ranks_map["prior_rank"])
                max_prior_bits = max(max_prior_bits, prior_bits)
                vid_bits = rank_to_bits(ranks_map["video_rank"])
                conf_bits = rank_to_bits(ranks_map["conflated_rank"])
                prior_ranks.append(prior_bits)
                video_ranks.append(vid_bits)
                conflated_ranks.append(conf_bits)
                all_passwords.append(password)

    # 2. Create Plot
    plt.figure(figsize=(18, 8))

    # Prior plot
    data = {"passwords": all_passwords, "Prior": prior_ranks}
    df = pd.DataFrame(data)
    dfl = pd.melt(df, ['passwords'])

    sns.lineplot(
        data=dfl,
        x="passwords",
        y="value",
        marker="o",
        label="Prior",
        linestyle='--',
        color="green",
        errorbar=None
    )

    # Video and Conflation plot
    data = {"passwords": all_passwords, "Video": video_ranks, "Prior + Video": conflated_ranks}
    df = pd.DataFrame(data)
    dfl = pd.melt(df, ['passwords'])

    ax1 = sns.pointplot(data=dfl, x="passwords", y="value", hue="variable",
                        errorbar=('ci', 95), #errorbar='se',
                        n_boot=1000,
                        seed=42,
                        capsize=0.15,
                        markers='o',
                        linestyles='--',
                        errwidth=1.5)

    max_prior_bits += 2

    # 3. Formatting
    if add_title:
        plt.title(f"Estimated attack strength on {title} passwords", fontsize=16)
    if not add_time:
        plt.ylabel("Password Strength (Bits)", fontsize=14)
        plt.xlabel(f"Password & Length", fontsize=14)
        plt.ylim(0, max_prior_bits)  # Adjust based on your max bits

    else:
        ax1.set_ylabel("Password Strength (Bits)", fontsize=14)
        ax1.set_xlabel(f"Password & Length", fontsize=14)
        ax1.set_ylim(0, max_prior_bits)
        ax1.legend(loc=legend_loc)

        # 3. Secondary Axis: Time to Crack
        ax2 = ax1.twinx()
        ax2.set_ylim(0, max_prior_bits)  # Must match ax1 limits

        milestones = [
            (48, "1 Hour"),
            (53, "1 Day"),
            (58, "1 Month"),
            (62, "1 Year"),
            (70, "Centuries")
        ]
        ax2.set_yticks([m[0] for m in milestones])
        ax2.set_yticklabels([m[1] for m in milestones])
        ax2.grid(False)  # Hide grid for 2nd axis to keep it clean

    # Add a horizontal line for "Crackable in 1 Hour" (assuming 10^10 guess/sec)
    # 1 hour ~ 3.6e13 guesses ~ 45 bits
    # plt.axhline(y=45, color='r', linestyle='--', alpha=0.5, label='Crackable in 1 Hour (GPU)')

    plt.legend(loc=legend_loc)
    plt.tight_layout()
    save_dir = "results/" + parent_dir_name
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/{save_title}", dpi=300)
    plt.show()


def plot_scenario_strength(all_scenario_videos, scenarios, password, title, parent_dir_name, save_title, color="skyblue", legend_loc="upper left", add_time=False, boxplot=True, add_title=False):
    data = []
    for scenario, scenario_videos in zip(scenarios, all_scenario_videos):
        for video in scenario_videos:
            data_path = os.path.join("data", parent_dir_name, video)
            ranks_path = os.path.join(data_path, "ranks", "ranks_map.pkl")
            if os.path.exists(ranks_path):
                with open(ranks_path, 'rb') as file:
                    ranks_map = pickle.load(file)
                pes_bits = rank_to_bits(ranks_map["pes_rank"])
                prior_bit = rank_to_bits(ranks_map["prior_rank"])
                vid_bits = rank_to_bits(ranks_map["video_rank"])
                conf_bits = rank_to_bits(ranks_map["conflated_rank"])
                data.append({"Scenario": scenario, "Bits": conf_bits})


    df = pd.DataFrame(data)
    # 2. Create Plot
    plt.figure(figsize=(14, 7))

    if boxplot:
        ax1 = sns.boxplot(
            data=df,
            x="Scenario",
            y="Bits",
            color=color, # Single color since x-axis differentiates
            width=0.5,  # Make boxes thinner
            showfliers=False  # Turn off outlier diamonds (we show points instead)
        )
    else:
        ax1 = sns.pointplot(data=df, x="Scenario", y="Bits",
                            errorbar=('ci', 95),
                            n_boot=1000,
                            seed=42,
                            capsize=0.15,
                            markers='o',
                            linestyles='--',
                            errwidth=1.5)

    # 3. Formatting
    if add_title:
        plt.title(f"Randomly generated password conflated ranks across different {title}", fontsize=16)
        #plt.title(f"Attack strength when pressing on the backspace key", fontsize=16)
    if not add_time:
        plt.ylabel("Password Strength (Bits)", fontsize=14)
        plt.xlabel(f"{title}", fontsize=14)
        plt.ylim(0, 105)  # Adjust based on your max bits

    else:
        ax1.set_ylabel("Password Strength (Bits)", fontsize=14)
        #ax1.set_xlabel(f"{title}", fontsize=14)
        ax1.set_xlabel('')
        ax1.set_ylim(0, 105)
        ax1.legend(loc=legend_loc)

        # 3. Secondary Axis: Time to Crack
        ax2 = ax1.twinx()
        ax2.set_ylim(0, 105)  # Must match ax1 limits

        milestones = [
            (48, "1 Hour"),
            (53, "1 Day"),
            (58, "1 Month"),
            (62, "1 Year"),
            (70, "Centuries"),
        ]
        ax2.set_yticks([m[0] for m in milestones])
        ax2.set_yticklabels([m[1] for m in milestones])
        ax2.grid(False)  # Hide grid for 2nd axis to keep it clean

    plt.legend(loc=legend_loc, bbox_to_anchor=(1, 1))
    plt.tight_layout()
    save_dir = "results/" + parent_dir_name
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/{save_title}", dpi=300)
    plt.show()


def plot_passwords_strengths_different_phones(users, phone_videos, passwords, phones, parent_dir_name, title, save_title, legend_loc="upper left", ranks_to_show="conf", add_title=False):
    prior_ranks = []
    video_ranks = [[] for _ in range(len(phones))]
    conflated_ranks = [[] for _ in range(len(phones))]
    all_passwords = []
    max_prior_bits = 0
    set_prior_flg = True
    for i, phone in enumerate(phones):
        for video, password in zip(phone_videos, passwords):
            for user in users:
                video_name = user + "_" + phone + "_" + video
                data_path = os.path.join("data", parent_dir_name, video_name)
                ranks_path = os.path.join(data_path, "ranks", "ranks_map.pkl")
                with open(ranks_path, 'rb') as file:
                    ranks_map = pickle.load(file)

                print(ranks_map)
                prior_bits = rank_to_bits(ranks_map["prior_rank"])
                max_prior_bits = max(max_prior_bits, prior_bits)
                vid_bits = rank_to_bits(ranks_map["video_rank"])
                conf_bits = rank_to_bits(ranks_map["conflated_rank"])
                if set_prior_flg:
                    prior_ranks.append(prior_bits)
                    all_passwords.append(password)
                video_ranks[i].append(vid_bits)
                conflated_ranks[i].append(conf_bits)
        set_prior_flg = False

    plt.figure(figsize=(18, 8))

    data = {"passwords": all_passwords, "Prior": prior_ranks}
    df = pd.DataFrame(data)
    dfl = pd.melt(df, ['passwords'])

    sns.lineplot(
        data=dfl,
        x="passwords",
        y="value",
        marker="o",
        label="Prior rank",
        linestyle='--',
        color="darkorchid",
        errorbar=None
    )

    if ranks_to_show == "all":
        data = {"passwords": all_passwords, "Video Pixel": video_ranks[0], "Conflated Pixel": conflated_ranks[0],
                "Video Iphone": video_ranks[1], "Conflated Iphone": conflated_ranks[1],
                "Video Samsung": video_ranks[2], "Conflated Samsung": conflated_ranks[2]}
    elif ranks_to_show == "video":
        data = {"passwords": all_passwords, "iPhone 16": video_ranks[1], "Pixel 10": video_ranks[0], "Galaxy A53": video_ranks[2]}
    else:
        data = {"passwords": all_passwords, "iPhone 16": conflated_ranks[1], "Pixel 10": conflated_ranks[0], "Galaxy A53": conflated_ranks[2]}
    df = pd.DataFrame(data)
    dfl = pd.melt(df, ['passwords'])

    ax1 = sns.pointplot(data=dfl, x="passwords", y="value", hue="variable",
                        errorbar=('ci', 95),  # errorbar='se',
                        n_boot=1000,
                        seed=42,
                        capsize=0.15,
                        markers='o',
                        linestyles='--',
                        errwidth=1.5)


    max_prior_bits += 2

    # 3. Formatting
    if add_title:
        plt.title(f"Estimated attack using different phones for {title} passwords", fontsize=16)
    ax1.set_ylabel("Password Strength (Bits)", fontsize=14)
    ax1.set_xlabel(f"Password & Length", fontsize=14)
    ax1.set_ylim(0, max_prior_bits)
    ax1.legend(loc=legend_loc)

    # 3. Secondary Axis: Time to Crack
    ax2 = ax1.twinx()
    ax2.set_ylim(0, max_prior_bits)  # Must match ax1 limits

    milestones = [
        (48, "1 Hour"),
        (53, "1 Day"),
        (58, "1 Month"),
        (62, "1 Year"),
        (70, "Centuries")
    ]
    ax2.set_yticks([m[0] for m in milestones])
    ax2.set_yticklabels([m[1] for m in milestones])
    ax2.grid(False)  # Hide grid for 2nd axis to keep it clean

    # Add a horizontal line for "Crackable in 1 Hour" (assuming 10^10 guess/sec)
    # 1 hour ~ 3.6e13 guesses ~ 45 bits
    # plt.axhline(y=45, color='r', linestyle='--', alpha=0.5, label='Crackable in 1 Hour (GPU)')

    plt.legend(loc=legend_loc)
    plt.tight_layout()
    save_dir = "results/" + parent_dir_name
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/{save_title}", dpi=300)
    plt.show()


def plot_attack_success_rate():
    videos = ["com8_Myspace0", "com9_Free2play", "com10_Junglelov3", "com11_Supording00", "com12_Apocaliptic4",
              "com13_MatrixGamer07", "com14_1Word1password", "com15_Romeo&Juliet101", "com16_#100Mildoller$!!",
              "gen8_9pkE!Bsy", "gen9_bSYjpP6i_", "gen10_@2tfb6XjhR", "gen11_yA#4a_SaZUx", "gen12_Py&$DGa3qWb6",
              "gen13_pZa$r59nPaBS5", "gen14_6Y_ttY9vybK8Pf", "gen15_7p5whefTpJ5_6&b", "gen16_iLaE%!H&2wnoAtA!"]
    passwords = ["c8", "c9", "c10", "c11", "c12", "c13", "c14", "c15", "c16", "g8", "g9", "g10", "g11", "g12", "g13", "g14", "g15", "g16"]
    parent_dir_name = "all_passwords"
    users = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "P11", "P12", "P13", "P14", "P15"]
    num_users = len(users)
    num_passwords = len(passwords)
    users_res, passwords_res = [0]*num_users, [0]*num_passwords
    for pass_idx, (video, password) in enumerate(zip(videos, passwords)):
        for user_idx, user in enumerate(users):
            video_name = user + "_" + video
            data_path = os.path.join("data", parent_dir_name, video_name)
            ranks_path = os.path.join(data_path, "ranks", "ranks_map.pkl")
            if os.path.exists(ranks_path):
                users_res[user_idx] += 1
                passwords_res[pass_idx] += 1

    acc = 100*sum(users_res)/(num_passwords*num_users)
    print(f"Final accuracy = {acc}")

    data_users = []
    for user_idx, user in enumerate(users):
        user_result = 100 * users_res[user_idx] / num_passwords
        data_users.append({"User": user, "Accuracy": user_result})
    df = pd.DataFrame(data_users)
    plt.figure(figsize=(14, 7))

    ax = sns.barplot(
        data=df,
        x="User",
        y="Accuracy",
        palette="muted",  # viridis",  # Good for academic papers
        edgecolor="black",  # Adds definition
        capsize=0.05,
        width=0.5
    )
    for p in ax.patches:
        ax.annotate(
            f'{p.get_height():.1f}',
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha='center', va='bottom')

    # 3. Formatting
    #plt.title(f"Users attack accuracy for all password set")
    plt.ylabel("Attack accuracy", fontsize=14)
    plt.xlabel("Participants", fontsize=14)
    plt.tight_layout()
    save_dir = "results/ablation/users"
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_dir, dpi=300)
    plt.show()

    data_passwords = []
    for pass_idx, user in enumerate(passwords):
        password_result = 100 * passwords_res[pass_idx] / num_users
        data_passwords.append({"Password": user, "Accuracy": password_result})
    df = pd.DataFrame(data_passwords)
    plt.figure(figsize=(14, 7))

    ax = sns.barplot(
        data=df,
        x="Password",
        y="Accuracy",
        palette="muted",  # viridis",  # Good for academic papers
        edgecolor="black",  # Adds definition
        capsize=0.05,
        width=0.5
    )

    for p in ax.patches:
        ax.annotate(
            f'{p.get_height():.1f}',
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha='center', va='bottom')

    # 3. Formatting
    #plt.title(f"Passwords attack accuracy for all users", fontsize=14)
    plt.ylabel("Attack accuracy", fontsize=14)
    plt.xlabel("Passwords")
    plt.tight_layout()
    save_dir = "results/ablation/passwords"
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_dir, dpi=300)
    plt.show()


def plot_height_test():
    scenarios = ["10cm", "30cm", "50cm", "70cm", "90cm"]
    users = ["p0", "p1"]
    num_version = 8
    password = "@2tfb6XjhR"
    videos = []
    for scenario in scenarios:
        scenario_videos = []
        for user in users:
            for i in range(1, num_version + 1):
                ver = "ver" + str(i)
                video_data_dir = user + "_" + scenario + "_" + password + "_" + ver
                scenario_videos.append(video_data_dir)
        videos.append(scenario_videos)
    parent_dir_name = "height_tests"
    title = "Attack height"
    save_title = "heights_results"
    plot_scenario_strength(videos, scenarios, password, title=title, parent_dir_name=parent_dir_name, save_title=save_title, add_time=True, boxplot=False)


def plot_distance_test():
    scenarios = ["0.8m", "1.8m", "2.4m", "3m"]
    users = ["p0", "p1"]
    num_version = 8
    password = "@2tfb6XjhR"
    videos = []
    for scenario in scenarios:
        scenario_videos = []
        for user in users:
            for i in range(1, num_version+1):
                ver = "ver" + str(i)
                video_data_dir = user + "_" + scenario + "_" + password + "_" + ver
                scenario_videos.append(video_data_dir)
        videos.append(scenario_videos)
    parent_dir_name = "distance_tests"
    title = "Attack distance"
    save_title = "distance_results"
    plot_scenario_strength(videos, scenarios, password, title=title, parent_dir_name=parent_dir_name, save_title=save_title, add_time=True, boxplot=False)


def plot_angle_test():
    scenarios = ["Front view (0°)\nThumb typing", "Front view (0°)\nIndex typing",
                 "Turned view (45°)\nThumb typing", "Turned view (45°)\nIndex typing",
                 "Side view (90°)\nThumb typing", "Side view (90°)\nIndex typing",]
    temp_scenarios = ["0deg", "45deg", "90deg"]
    users = ["p0", "p1"]
    num_version = 8
    password = "@2tfb6XjhR"
    videos = []
    for scenario in temp_scenarios:
        for user in users:
            scenario_videos = []
            for i in range(1, num_version+1):
                ver = "ver" + str(i)
                video_data_dir = user + "_" + scenario + "_" + password + "_" + ver
                scenario_videos.append(video_data_dir)
            videos.append(scenario_videos)
    parent_dir_name = "angle_tests"
    title = "Attack angle"
    save_title = "angle_results"
    color = "darksalmon"
    plot_scenario_strength(videos, scenarios, password, title=title, parent_dir_name=parent_dir_name, save_title=save_title, color=color, add_time=True)

    scenarios = ["Front view (0°)", "Turned view (45°)", "Side view (90°)"]
    videos = []
    for scenario in temp_scenarios:
        scenario_videos = []
        for user in users:
            if scenario == "90deg" and user == "p0":
                continue
            for i in range(1, num_version + 1):
                ver = "ver" + str(i)
                video_data_dir = user + "_" + scenario + "_" + password + "_" + ver
                scenario_videos.append(video_data_dir)
        videos.append(scenario_videos)
    save_title = "angle_results_full"
    plot_scenario_strength(videos, scenarios, password, title=title, parent_dir_name=parent_dir_name, save_title=save_title, color=color, add_time=True)


def plot_backspace_test():
    scenarios = ["No backspace", "1 Backspace", "2 backspaces"]
    dir_names = ["_com10_1Piece4You", "_1backspace_1Piecez4You", "_2backspace_1Piece4xzYou"]
    users = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15"]
    videos = []
    for dir in dir_names:
        scenario_videos = []
        for user in users:
            video_data_dir = user + dir
            scenario_videos.append(video_data_dir)
        videos.append(scenario_videos)
    parent_dir_name = "backspace_tests"
    title = "backspace"
    save_title = "backspace_results"
    password = "1Piece4You"
    color = "lightgreen"
    # The max rank in backspace is e21
    plot_scenario_strength(videos, scenarios, password, title=title, parent_dir_name=parent_dir_name, save_title=save_title, color=color, add_time=True)


def plot_phone_test_common():
    videos = ["com8_Myspace0", "com9_Free2play", "com10_Junglelov3","com11_Supording00", "com12_Apocaliptic4",
              "com13_MatrixGamer07", "com14_1Word1password", "com15_Romeo&Juliet101", "com16_#100Mildoller$!!"]
    passwords = ["8\nMyspace0", "9\nFree2play", "10\nJunglelov3", "11\nSupording00", "12\nApocaliptic4", "13\nMatrixGamer07", "14\n1Word1password", "15\nRomeo&Juliet101", "16\n#100Mildoller$!!"]
    users = ["p0", "p1"]
    phones = ["pixel", "iphone", "samsung"]
    parent_dir_name = "phone_tests"
    title = "common"
    ranks_to_show = "conf"
    save_title = "phones_results_" + ranks_to_show + "_" + title
    legend_loc = 'upper left'
    plot_passwords_strengths_different_phones(users, videos, passwords, phones, parent_dir_name, title, save_title, legend_loc, ranks_to_show)


def plot_phone_test_generated():
    videos = ["gen8_9pkE!Bsy", "gen9_bSYjpP6i_", "gen10_@2tfb6XjhR", "gen11_yA#4a_SaZUx", "gen12_Py&$DGa3qWb6",
              "gen13_pZa$r59nPaBS5", "gen14_6Y_ttY9vybK8Pf", "gen15_7p5whefTpJ5_6&b","gen16_iLaE%!H&2wnoAtA!"]
    passwords = ["8\n9pkE!Bsy", "9\nbSYjpP6i*", "10\n@2tfb6XjhR", "11\nyA#4a*SaZUx", "12\nPy&$DGa3qWb6", "13\npZa$r59nPaBS5", "14\n6Y*ttY9vybK8Pf", "15\n7p5whefTpJ5*6&b", "16\niLaE%!H&2wnoAtA!"]
    users = ["p0", "p1"]
    phones = ["pixel", "iphone", "samsung"]
    parent_dir_name = "phone_tests"
    title = "generated"
    ranks_to_show = "conf"
    save_title = "phones_results_" + ranks_to_show + "_" + title
    legend_loc = 'upper left'
    plot_passwords_strengths_different_phones(users, videos, passwords, phones, parent_dir_name, title, save_title, legend_loc, ranks_to_show)


def plot_common_password_strength():
    videos = ["com8_Myspace0", "com9_Free2play", "com10_Junglelov3", "com11_Supording00",
              "com12_Apocaliptic4", "com13_MatrixGamer07", "com14_1Word1password", "com15_Romeo&Juliet101", "com16_#100Mildoller$!!"]
    passwords = ["8\nMyspace0", "9\nFree2play", "10\nJunglelov3", "11\nSupording00", "12\nApocaliptic4", "13\nMatrixGamer07", "14\n1Word1password", "15\nRomeo&Juliet101", "16\n#100Mildoller$!!"]
    parent_dir_name = "all_passwords"
    users = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15"]
    title = "common"
    save_title = "avg_common"
    plot_passwords_strengths(users, videos, passwords, title=title, parent_dir_name=parent_dir_name, save_title=save_title, add_time=True, add_title=False, added_idx=0)


def plot_generated_password_strength():
    videos = ["gen8_9pkE!Bsy", "gen9_bSYjpP6i_", "gen10_@2tfb6XjhR", "gen11_yA#4a_SaZUx", "gen12_Py&$DGa3qWb6",
              "gen13_pZa$r59nPaBS5", "gen14_6Y_ttY9vybK8Pf", "gen15_7p5whefTpJ5_6&b", "gen16_iLaE%!H&2wnoAtA!"]
    passwords = ["8\n9pkE!Bsy", "9\nbSYjpP6i*", "10\n@2tfb6XjhR", "11\nyA#4a*SaZUx", "12\nPy&$DGa3qWb6", "13\npZa$r59nPaBS5", "14\n6Y*ttY9vybK8Pf", "15\n7p5whefTpJ5*6&b", "16\niLaE%!H&2wnoAtA!"]
    parent_dir_name = "all_passwords"
    users = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15"]
    title = "generated"
    save_title = "avg_generated"
    plot_passwords_strengths(users, videos, passwords, title=title, parent_dir_name=parent_dir_name, save_title=save_title, add_time=True, add_title=False, added_idx=9)


def plot_phone_ablation():
    videos = ["com8_Myspace0", "com9_Free2play", "com10_Junglelov3",
              "com11_Supording00",
              "com12_Apocaliptic4", "com13_MatrixGamer07", "com14_1Word1password",
              "com15_Romeo&Juliet101", "com16_#100Mildoller$!!",
              "gen8_9pkE!Bsy", "gen9_bSYjpP6i_", "gen10_@2tfb6XjhR",
              "gen11_yA#4a_SaZUx", "gen12_Py&$DGa3qWb6",
              "gen13_pZa$r59nPaBS5", "gen14_6Y_ttY9vybK8Pf", "gen15_7p5whefTpJ5_6&b",
              "gen16_iLaE%!H&2wnoAtA!"]
    passwords = ["Myspace0", "Free2play", "Junglelov3", "Supording00", "Apocaliptic4", "MatrixGamer07",
                 "1Word1password", "Romeo&Juliet101", "#100Mildoller$!!",
                 "9pkE!Bsy", "bSYjpP6i*", "@2tfb6XjhR", "yA#4a*SaZUx", "Py&$DGa3qWb6",
                 "pZa$r59nPaBS5", "6Y*ttY9vybK8Pf", "7p5whefTpJ5*6&b", "iLaE%!H&2wnoAtA!"]
    users = ["p0", "p1"]
    phones = ["pixel", "iphone", "samsung"]
    phone_names = [" Pixel 10", "Iphone 16", "Galaxy A53"]
    parent_dir_name = "phone_tests"
    save_title = "phones_ablation"
    legend_loc = 'upper left'
    data = []
    total_len = len(passwords) * len(users)
    for phone, pname in zip(phones, phone_names):
        conf_bits, conf_bits2, conf_bits3 = 0, 0, 0
        for video, password in zip(videos, passwords):
            for user in users:
                video_name = user + "_" + phone + "_" + video
                data_path = os.path.join("data", parent_dir_name, video_name)
                output_dir = os.path.join(data_path, "ranks")
                with open(f"{output_dir}/ranks_map.pkl", 'rb') as file:
                    ranks_map = pickle.load(file)
                with open(f"{output_dir}/ranks_map_0.3.pkl", 'rb') as file:
                    ranks_map2 = pickle.load(file)
                with open(f"{output_dir}/ranks_map_0.4.pkl", 'rb') as file:
                    ranks_map3 = pickle.load(file)
                conf_bits += rank_to_bits(ranks_map["conflated_rank"])
                conf_bits2 += rank_to_bits(ranks_map2["conflated_rank"])
                conf_bits3 += rank_to_bits(ranks_map3["conflated_rank"])

        conf_bits /= total_len
        conf_bits2 /= total_len
        conf_bits3 /= total_len
        data.append({"Phone": pname, "Method": f"Dynamic keyboard ratio rank", "Bits": conf_bits})
        data.append({"Phone": pname, "Method": f"0.3 keyboard ratio rank", "Bits": conf_bits2})
        data.append({"Phone": pname, "Method": f"0.4 keyboard ratio rank", "Bits": conf_bits3})


    df = pd.DataFrame(data)
    # 2. Create Plot
    plt.figure(figsize=(14, 7))

    ax1 = sns.barplot(
        data=df,
        x="Phone",
        y="Bits",
        hue="Method",
        palette="muted", # viridis",  # Good for academic papers
        edgecolor="black",  # Adds definition
        capsize=0.05
    )

    # 3. Formatting
    #plt.title(f"Average attack strength with different keyboard ratios", fontsize=16)
    ax1.set_ylabel("Password Strength (Bits)", fontsize=14)
    ax1.set_xlabel(f"Smartphone devices", fontsize=14)
    ax1.set_ylim(0, 105)
    ax1.legend(loc=legend_loc)

    # 3. Secondary Axis: Time to Crack
    ax2 = ax1.twinx()
    ax2.set_ylim(0, 105)  # Must match ax1 limits

    milestones = [
        (48, "1 Hour"),
        (53, "1 Day"),
        (58, "1 Month"),
        (62, "1 Year"),
        (70, "Centuries")
    ]
    ax2.set_yticks([m[0] for m in milestones])
    ax2.set_yticklabels([m[1] for m in milestones])
    ax2.grid(False)  # Hide grid for 2nd axis to keep it clean

    plt.legend(loc=legend_loc, bbox_to_anchor=(1, 1))
    plt.tight_layout()
    save_dir = "results/ablation"
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/{save_title}", dpi=300)  # High DPI for thesis
    plt.show()


# Run
if __name__ == "__main__":
    plot_common_password_strength()
    plot_generated_password_strength()
    plot_backspace_test()

    plot_distance_test()
    plot_height_test()
    plot_angle_test()

    plot_phone_test_common()
    plot_phone_test_generated()

    plot_attack_success_rate()
    plot_phone_ablation()

