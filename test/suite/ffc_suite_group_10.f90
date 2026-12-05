module ffc_suite_group_10
    use ffc_case_test_session_matmul_rank34_compiler, only: &
        case_test_session_matmul_rank34_compiler
    use ffc_case_test_session_matmul_vector_compiler, only: &
        case_test_session_matmul_vector_compiler
    use ffc_case_test_session_maxloc_minloc_rank234_compiler, only: &
        case_test_session_maxloc_minloc_rank234_compiler
    use ffc_case_test_session_merge_character_compiler, only: &
        case_test_session_merge_character_compiler
    use ffc_case_test_session_merge_reduction_oracle_compiler, only: &
        case_test_session_merge_reduction_oracle_compiler
    use ffc_case_test_session_mixed_kind_real_expr_compiler, only: &
        case_test_session_mixed_kind_real_expr_compiler
    use ffc_case_test_session_module_allocatable_rank34_compiler, only: &
        case_test_session_module_allocatable_rank34_compiler
    use ffc_case_test_session_module_array_variable_compiler, only: &
        case_test_session_module_array_variable_compiler
    use ffc_case_test_session_module_char_result_compiler, only: &
        case_test_session_module_char_result_compiler
    use ffc_case_test_session_module_constant_scope_compiler, only: &
        case_test_session_module_constant_scope_compiler
    use ffc_case_test_session_module_derived_arg_compiler, only: &
        case_test_session_module_derived_arg_compiler
    use ffc_case_test_session_module_derived_variable_compiler, only: &
        case_test_session_module_derived_variable_compiler
    use ffc_case_test_session_module_exports_derived_type_compiler, only: &
        case_test_session_module_exports_derived_type_compiler
    use ffc_case_test_session_module_fixed_rank4_compiler, only: &
        case_test_session_module_fixed_rank4_compiler
    use ffc_case_test_session_module_internal_proc_compiler, only: &
        case_test_session_module_internal_proc_compiler
    use ffc_case_test_session_module_multi_name_var_compiler, only: &
        case_test_session_module_multi_name_var_compiler
    use ffc_case_test_session_module_parameter_kind_compiler, only: &
        case_test_session_module_parameter_kind_compiler
    use ffc_case_test_session_module_procedure_compiler, only: &
        case_test_session_module_procedure_compiler
    use ffc_case_test_session_module_variable_compiler, only: &
        case_test_session_module_variable_compiler
    use ffc_case_test_session_module_variable_dummy_shadow_compiler, only: &
        case_test_session_module_variable_dummy_shadow_compiler
    use ffc_case_test_session_module_visibility_compiler, only: &
        case_test_session_module_visibility_compiler
    use ffc_case_test_session_multi_allocate_compiler, only: &
        case_test_session_multi_allocate_compiler
    use ffc_case_test_session_multi_declaration_compiler, only: &
        case_test_session_multi_declaration_compiler
    use ffc_case_test_session_multi_value_print_compiler, only: &
        case_test_session_multi_value_print_compiler
    use ffc_case_test_session_namelist_compiler, only: &
        case_test_session_namelist_compiler
    use ffc_case_test_session_namelist_module_compiler, only: &
        case_test_session_namelist_module_compiler
    use ffc_case_test_session_namelist_read_compiler, only: &
        case_test_session_namelist_read_compiler
    use ffc_case_test_session_narrow_int_array_compiler, only: &
        case_test_session_narrow_int_array_compiler
    use ffc_case_test_session_nested_character_substring_compiler, only: &
        case_test_session_nested_character_substring_compiler
    use ffc_case_test_session_nested_do_tail_compiler, only: &
        case_test_session_nested_do_tail_compiler
    use ffc_case_test_session_nested_implied_do_compiler, only: &
        case_test_session_nested_implied_do_compiler
    use ffc_case_test_session_non_integer_procedure_compiler, only: &
        case_test_session_non_integer_procedure_compiler
    implicit none
    private
    public :: run_group
contains
    subroutine run_group(name, matched)
        character(len=*), intent(in) :: name
        logical, intent(out) :: matched

        matched = .true.
        select case (name)
        case ("test_session_matmul_rank34_compiler")
            call case_test_session_matmul_rank34_compiler()
        case ("test_session_matmul_vector_compiler")
            call case_test_session_matmul_vector_compiler()
        case ("test_session_maxloc_minloc_rank234_compiler")
            call case_test_session_maxloc_minloc_rank234_compiler()
        case ("test_session_merge_character_compiler")
            call case_test_session_merge_character_compiler()
        case ("test_session_merge_reduction_oracle_compiler")
            call case_test_session_merge_reduction_oracle_compiler()
        case ("test_session_mixed_kind_real_expr_compiler")
            call case_test_session_mixed_kind_real_expr_compiler()
        case ("test_session_module_allocatable_rank34_compiler")
            call case_test_session_module_allocatable_rank34_compiler()
        case ("test_session_module_array_variable_compiler")
            call case_test_session_module_array_variable_compiler()
        case ("test_session_module_char_result_compiler")
            call case_test_session_module_char_result_compiler()
        case ("test_session_module_constant_scope_compiler")
            call case_test_session_module_constant_scope_compiler()
        case ("test_session_module_derived_arg_compiler")
            call case_test_session_module_derived_arg_compiler()
        case ("test_session_module_derived_variable_compiler")
            call case_test_session_module_derived_variable_compiler()
        case ("test_session_module_exports_derived_type_compiler")
            call case_test_session_module_exports_derived_type_compiler()
        case ("test_session_module_fixed_rank4_compiler")
            call case_test_session_module_fixed_rank4_compiler()
        case ("test_session_module_internal_proc_compiler")
            call case_test_session_module_internal_proc_compiler()
        case ("test_session_module_multi_name_var_compiler")
            call case_test_session_module_multi_name_var_compiler()
        case ("test_session_module_parameter_kind_compiler")
            call case_test_session_module_parameter_kind_compiler()
        case ("test_session_module_procedure_compiler")
            call case_test_session_module_procedure_compiler()
        case ("test_session_module_variable_compiler")
            call case_test_session_module_variable_compiler()
        case ("test_session_module_variable_dummy_shadow_compiler")
            call case_test_session_module_variable_dummy_shadow_compiler()
        case ("test_session_module_visibility_compiler")
            call case_test_session_module_visibility_compiler()
        case ("test_session_multi_allocate_compiler")
            call case_test_session_multi_allocate_compiler()
        case ("test_session_multi_declaration_compiler")
            call case_test_session_multi_declaration_compiler()
        case ("test_session_multi_value_print_compiler")
            call case_test_session_multi_value_print_compiler()
        case ("test_session_namelist_compiler")
            call case_test_session_namelist_compiler()
        case ("test_session_namelist_module_compiler")
            call case_test_session_namelist_module_compiler()
        case ("test_session_namelist_read_compiler")
            call case_test_session_namelist_read_compiler()
        case ("test_session_narrow_int_array_compiler")
            call case_test_session_narrow_int_array_compiler()
        case ("test_session_nested_character_substring_compiler")
            call case_test_session_nested_character_substring_compiler()
        case ("test_session_nested_do_tail_compiler")
            call case_test_session_nested_do_tail_compiler()
        case ("test_session_nested_implied_do_compiler")
            call case_test_session_nested_implied_do_compiler()
        case ("test_session_non_integer_procedure_compiler")
            call case_test_session_non_integer_procedure_compiler()
        case default
            matched = .false.
        end select
    end subroutine run_group
end module ffc_suite_group_10
