class MVTecHierarchyBuilder:

    MVTEC_HIERARCHIES = {
        # ===== 1. Bottle (瓶子) =====
        'bottle': {
            'broken': ['broken_large', 'broken_small'],
            'contamination': ['contamination'],
        },

        # ===== 2. Cable (电缆) =====
        'cable': {
            'cut_damage': ['cut_inner_insulation', 'cut_outer_insulation'],
            'physical_damage': ['bent_wire', 'poke_insulation', 'cable_swap'],
            'missing': ['missing_wire', 'missing_cable'],
            'combined': ['combined']
        },

        # ===== 3. Capsule (胶囊) =====
        'capsule': {
            'deformation': ['squeeze'],
            'surface_damage': ['scratch', 'poke'],
            'structural_defect': ['crack', 'faulty_imprint']
        },

        # ===== 4. Carpet (地毯) =====
        'carpet': {
            'color_defect': ['color'],
            'cut_damage': ['cut'],
            'hole_damage': ['hole'],
            'thread_defect': ['metal_contamination', 'thread']
        },

        # ===== 5. Grid (网格) =====
        'grid': {
            'structural': ['bent', 'broken'],
            'surface': ['glue', 'metal_contamination'],
            'thread': ['thread']
        },

        # ===== 6. Hazelnut (榛子) =====
        'hazelnut': {
            'crack': ['crack'],
            'cut': ['cut'],
            'hole': ['hole'],
            'print_defect': ['print']
        },

        # ===== 7. Leather (皮革) =====
        'leather': {
            'color': ['color'],
            'cut': ['cut'],
            'fold': ['fold'],
            'surface': ['glue', 'poke']
        },

        # ===== 8. Metal Nut (金属螺母) =====
        'metal_nut': {
            'structural': ['bent', 'flip'],
            'surface': ['color', 'scratch']
        },

        # ===== 9. Pill (药丸) =====
        'pill': {
            'crack': ['crack', 'faulty_imprint'],
            'contamination': ['contamination', 'color'],
            'shape': ['pill_type'],
            'scratch': ['scratch'],
            'combined': ['combined']
        },

        # ===== 10. Screw (螺丝) =====
        'screw': {
            'thread_defect': ['thread_side', 'thread_top'],
            'head_defect': ['scratch_head'],
            'neck_defect': ['scratch_neck'],
            'manipulation': ['manipulated_front']
        },

        # ===== 11. Tile (瓷砖) =====
        'tile': {
            'crack': ['crack'],
            'surface': ['glue_strip', 'gray_stroke'],
            'rough': ['rough', 'oil']
        },

        # ===== 12. Toothbrush (牙刷) =====
        'toothbrush': {
            'defective': ['defective']
        },

        # ===== 13. Transistor (晶体管) =====
        'transistor': {
            'structural': ['bent_lead', 'cut_lead'],
            'placement': ['misplaced', 'damaged_case']
        },

        # ===== 14. Wood (木材) =====
        'wood': {
            'color': ['color'],
            'structural': ['combined', 'hole'],
            'surface': ['liquid', 'scratch']
        },

        # ===== 15. Zipper (拉链) =====
        'zipper': {
            'structural': ['broken_teeth'],
            'fabric': ['fabric_border', 'fabric_interior'],
            'combined': ['combined'],
            'other': ['rough', 'split_teeth', 'squeezed_teeth']
        }
    }

    @classmethod
    def get_hierarchy(cls, category, defect_types):
        if category not in cls.MVTEC_HIERARCHIES:
            print(f"未定义 {category} 的层次结构,使用自动分组")
            return cls._auto_group(defect_types)

        predefined_hierarchy = cls.MVTEC_HIERARCHIES[category]

        # 验证预定义层次结构是否覆盖所有缺陷类型
        covered = set()
        for fine_classes in predefined_hierarchy.values():
            covered.update(fine_classes)

        actual_defects = set(defect_types)
        missing = actual_defects - covered
        extra = covered - actual_defects

        if missing or extra:
            print(f" {category} 层次结构不匹配:")
            if missing:
                print(f"   缺少: {missing}")
            if extra:
                print(f"   多余: {extra}")

            # 动态调整
            adjusted_hierarchy = {}
            for coarse, fine_list in predefined_hierarchy.items():
                valid_fine = [f for f in fine_list if f in actual_defects]
                if valid_fine:
                    adjusted_hierarchy[coarse] = valid_fine

            if missing:
                adjusted_hierarchy['other'] = list(missing)

            return adjusted_hierarchy

        return predefined_hierarchy

    @classmethod
    def _auto_group(cls, defect_types):
        from collections import defaultdict

        groups = defaultdict(list)

        for dtype in defect_types:
            if '_' in dtype:
                key = dtype.split('_')[0]
            else:
                key = dtype[:min(4, len(dtype))]

            groups[key].append(dtype)

        final_groups = {}
        singletons = []

        for key, items in groups.items():
            if len(items) >= 2:
                final_groups[key] = items
            else:
                singletons.extend(items)

        if singletons:
            if len(singletons) > 3:
                for s in singletons:
                    final_groups[s] = [s]
            else:
                final_groups['other'] = singletons

        return final_groups

    @classmethod
    def print_all_hierarchies(cls):
        print("=" * 80)
        print("MVTec 15类完整层次结构")
        print("=" * 80)

        for category, hierarchy in cls.MVTEC_HIERARCHIES.items():
            total_defects = sum(len(fine) for fine in hierarchy.values())
            print(f"\n{category.upper()} ({total_defects}种缺陷, {len(hierarchy)}个粗类)")
            print("-" * 60)

            for coarse_name, fine_classes in hierarchy.items():
                if len(fine_classes) == 1:
                    print(f"   {coarse_name:20s} → {fine_classes[0]}")
                else:
                    print(f"   {coarse_name:20s} → {len(fine_classes)}个细类:")
                    for fine in fine_classes:
                        print(f"      ├─ {fine}")
