module ffc_suite_group_08
    use ffc_case_test_session_implicit_dimension_data_compiler, only: &
        case_test_session_implicit_dimension_data_compiler
    use ffc_case_test_session_implicit_function_result_compiler, only: &
        case_test_session_implicit_function_result_compiler
    use ffc_case_test_session_implicit_typing_standard_compiler, only: &
        case_test_session_implicit_typing_standard_compiler
    use ffc_case_test_session_imported_module_kind_compiler, only: &
        case_test_session_imported_module_kind_compiler
    use ffc_case_test_session_include_compiler, only: &
        case_test_session_include_compiler
    use ffc_case_test_session_inferred_integer_compiler, only: &
        case_test_session_inferred_integer_compiler
    use ffc_case_test_session_inferred_logical_compiler, only: &
        case_test_session_inferred_logical_compiler
    use ffc_case_test_session_inferred_module_compiler, only: &
        case_test_session_inferred_module_compiler
    use ffc_case_test_session_inferred_real_compiler, only: &
        case_test_session_inferred_real_compiler
    use ffc_case_test_session_inquire_compiler, only: &
        case_test_session_inquire_compiler
    use ffc_case_test_session_inquire_file_expression_compiler, only: &
        case_test_session_inquire_file_expression_compiler
    use ffc_case_test_session_inquiry_fold_compiler, only: &
        case_test_session_inquiry_fold_compiler
    use ffc_case_test_session_integer8_array_reduction_compiler, only: &
        case_test_session_integer8_array_reduction_compiler
    use ffc_case_test_session_integer8_function_compiler, only: &
        case_test_session_integer8_function_compiler
    use ffc_case_test_session_integer8_loop_accumulation_compiler, only: &
        case_test_session_integer8_loop_accumulation_compiler
    use ffc_case_test_session_integer_call_real_operand_compiler, only: &
        case_test_session_integer_call_real_operand_compiler
    use ffc_case_test_session_integer_character_width_compiler, only: &
        case_test_session_integer_character_width_compiler
    use ffc_case_test_session_integer_function_compiler, only: &
        case_test_session_integer_function_compiler
    use ffc_case_test_session_integer_intrinsic_compiler, only: &
        case_test_session_integer_intrinsic_compiler
    use ffc_case_test_session_integer_kind64_compiler, only: &
        case_test_session_integer_kind64_compiler
    use ffc_case_test_session_integer_kind_compare_compiler, only: &
        case_test_session_integer_kind_compare_compiler
    use ffc_case_test_session_integer_kind_i8_i16_compiler, only: &
        case_test_session_integer_kind_i8_i16_compiler
    use ffc_case_test_session_integer_pow_compiler, only: &
        case_test_session_integer_pow_compiler
    use ffc_case_test_session_integer_subroutine_compiler, only: &
        case_test_session_integer_subroutine_compiler
    use ffc_case_test_session_integer_variable_compiler, only: &
        case_test_session_integer_variable_compiler
    use ffc_case_test_session_interface_external_call_compiler, only: &
        case_test_session_interface_external_call_compiler
    use ffc_case_test_session_internal_ex_format_compiler, only: &
        case_test_session_internal_ex_format_compiler
    use ffc_case_test_session_internal_read_compiler, only: &
        case_test_session_internal_read_compiler
    use ffc_case_test_session_internal_read_list_directed_compiler, only: &
        case_test_session_internal_read_list_directed_compiler
    use ffc_case_test_session_internal_write_compiler, only: &
        case_test_session_internal_write_compiler
    use ffc_case_test_session_internal_write_compound_compiler, only: &
        case_test_session_internal_write_compound_compiler
    use ffc_case_test_session_intrinsic_dispatch_compiler, only: &
        case_test_session_intrinsic_dispatch_compiler
    implicit none
    private
    public :: run_group
contains
    subroutine run_group(name, matched)
        character(len=*), intent(in) :: name
        logical, intent(out) :: matched

        matched = .true.
        select case (name)
        case ("test_session_implicit_dimension_data_compiler")
            call case_test_session_implicit_dimension_data_compiler()
        case ("test_session_implicit_function_result_compiler")
            call case_test_session_implicit_function_result_compiler()
        case ("test_session_implicit_typing_standard_compiler")
            call case_test_session_implicit_typing_standard_compiler()
        case ("test_session_imported_module_kind_compiler")
            call case_test_session_imported_module_kind_compiler()
        case ("test_session_include_compiler")
            call case_test_session_include_compiler()
        case ("test_session_inferred_integer_compiler")
            call case_test_session_inferred_integer_compiler()
        case ("test_session_inferred_logical_compiler")
            call case_test_session_inferred_logical_compiler()
        case ("test_session_inferred_module_compiler")
            call case_test_session_inferred_module_compiler()
        case ("test_session_inferred_real_compiler")
            call case_test_session_inferred_real_compiler()
        case ("test_session_inquire_compiler")
            call case_test_session_inquire_compiler()
        case ("test_session_inquire_file_expression_compiler")
            call case_test_session_inquire_file_expression_compiler()
        case ("test_session_inquiry_fold_compiler")
            call case_test_session_inquiry_fold_compiler()
        case ("test_session_integer8_array_reduction_compiler")
            call case_test_session_integer8_array_reduction_compiler()
        case ("test_session_integer8_function_compiler")
            call case_test_session_integer8_function_compiler()
        case ("test_session_integer8_loop_accumulation_compiler")
            call case_test_session_integer8_loop_accumulation_compiler()
        case ("test_session_integer_call_real_operand_compiler")
            call case_test_session_integer_call_real_operand_compiler()
        case ("test_session_integer_character_width_compiler")
            call case_test_session_integer_character_width_compiler()
        case ("test_session_integer_function_compiler")
            call case_test_session_integer_function_compiler()
        case ("test_session_integer_intrinsic_compiler")
            call case_test_session_integer_intrinsic_compiler()
        case ("test_session_integer_kind64_compiler")
            call case_test_session_integer_kind64_compiler()
        case ("test_session_integer_kind_compare_compiler")
            call case_test_session_integer_kind_compare_compiler()
        case ("test_session_integer_kind_i8_i16_compiler")
            call case_test_session_integer_kind_i8_i16_compiler()
        case ("test_session_integer_pow_compiler")
            call case_test_session_integer_pow_compiler()
        case ("test_session_integer_subroutine_compiler")
            call case_test_session_integer_subroutine_compiler()
        case ("test_session_integer_variable_compiler")
            call case_test_session_integer_variable_compiler()
        case ("test_session_interface_external_call_compiler")
            call case_test_session_interface_external_call_compiler()
        case ("test_session_internal_ex_format_compiler")
            call case_test_session_internal_ex_format_compiler()
        case ("test_session_internal_read_compiler")
            call case_test_session_internal_read_compiler()
        case ("test_session_internal_read_list_directed_compiler")
            call case_test_session_internal_read_list_directed_compiler()
        case ("test_session_internal_write_compiler")
            call case_test_session_internal_write_compiler()
        case ("test_session_internal_write_compound_compiler")
            call case_test_session_internal_write_compound_compiler()
        case ("test_session_intrinsic_dispatch_compiler")
            call case_test_session_intrinsic_dispatch_compiler()
        case default
            matched = .false.
        end select
    end subroutine run_group
end module ffc_suite_group_08
