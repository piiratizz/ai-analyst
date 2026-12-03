### ❓ Яка конверсія з start_trial у purchase за маркетинговими каналами? Відсортуй за спаданням

```python
trial_users = events[events['event_name'] == 'start_trial'][['user_id']].drop_duplicates().merge(users[['user_id', 'marketing_channel']], on='user_id')
purchase_user_ids = set(events[events['event_name'] == 'purchase']['user_id'])
trial_users['converted'] = trial_users['user_id'].isin(purchase_user_ids)

result = (
    trial_users.groupby('marketing_channel')
    .agg(
        trial_users=('user_id', 'nunique'),
        converted_users=('converted', 'sum')
    )
    .assign(conversion_rate=lambda x: (x['converted_users'] / x['trial_users']).round(4))
    .sort_values(by='conversion_rate', ascending=False)
    .reset_index()
)
```
_Код відбирає унікальних користувачів із подією start_trial, визначає, хто з них здійснив покупку (purchase), після чого розраховує частку конверсії для кожного маркетингового каналу та сортує результат за спаданням._

Припущення: Конверсія розраховується як відношення унікальних користувачів із триалом, які також здійснили покупку, до загальної кількості унікальних користувачів із триалом у кожному каналі.

|    | marketing_channel   |   trial_users |   converted_users |   conversion_rate |
|---:|:--------------------|--------------:|------------------:|------------------:|
|  0 | organic             |           180 |                97 |            0.5389 |
|  1 | unknown             |            23 |                12 |            0.5217 |
|  2 | referral            |            77 |                38 |            0.4935 |
|  3 | google_ads          |           130 |                61 |            0.4692 |
|  4 | facebook_ads        |           124 |                58 |            0.4677 |
|  5 | apple_search        |            56 |                26 |            0.4643 |
|  6 | email               |            52 |                23 |            0.4423 |

**Відповідь:** Найвищу конверсію з start_trial у purchase має канал organic з показником conversion_rate 0.5389 (97 конвертованих з 180 користувачів), за ним ідуть unknown (0.5217) та referral (0.4935). Потім розмістилися google_ads (0.4692), facebook_ads (0.4677) та apple_search (0.4643), а найнижчу конверсію показує email (0.4423).
> ✅ Перевірка чисел: 9/9 підтверджено даними
