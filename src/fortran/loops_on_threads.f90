! Which do concurrent can run on several threads, and the loop that they share. The standard says that the iterations have no order, and
! that a variable without a locality is either defined in one iteration only or defined in each iteration before it is used there. Scalars
! of the second kind become variables of each thread. Arrays have to have the index of the shared loop among their subscripts.
module loops_on_threads
  use, intrinsic :: iso_fortran_env, only: int64
  use messages, only: has_one_thread, shares_no_loops
  use tree, only: node, child_of_kind, e_name, e_element, e_part, e_member, e_call, e_intrinsic, e_images, &
                  e_binary, e_literal, e_named, e_alternate
  use symbols, only: symbol, types, s_variable, intent_in, b_integer, b_real, b_logical
  use references, only: dummy_at, dummy_number
  use expressions, only: is_symbol
  use constant_values, only: find_value
  use fortran_tokens, only: token, statement, statement_of
  use rule_numbers, only: r_loop_control, r_concurrent_header, r_concurrent_control, r_concurrent_locality, r_assignment_stmt, &
                          r_call_stmt, r_do_construct, r_if_stmt, r_if_construct, r_if_then_stmt, r_else_if_stmt, &
                          r_else_stmt, r_end_if_stmt, r_case_construct, r_select_case_stmt, r_case_stmt, r_end_select_stmt, &
                          r_case_selector, r_case_value_range, r_case_value, r_where_stmt, r_where_construct, &
                          r_where_construct_stmt, r_where_body_construct, r_where_assignment_stmt, r_masked_elsewhere_stmt, &
                          r_elsewhere_stmt, r_end_where_stmt, r_block, r_continue_stmt, r_cycle_stmt, r_end_do_stmt
  implicit none
  private
  public :: find_shared_loop, own, owns, work

  integer, parameter :: index_limit = 15, array_limit = 100, own_limit = 100
  integer :: own(own_limit), owns                    ! scalars that each thread has for itself
  integer(int64) :: work                             ! operations of a round, more or less
  logical :: is_fit
  integer :: indices, index_of(index_limit)          ! symbols
  logical :: is_divided(index_limit)                 ! each array that changes has this index among its subscripts
  integer :: changed(array_limit), changes, dimension_of(array_limit*index_limit)
  integer(int64) :: offset_of(array_limit*index_limit)
  integer :: seen(own_limit), seen_count             ! scalars that are used before they are defined
  integer :: loop_scope
  integer(int64) :: weight

contains

  ! first: the first part of the do construct. control: r_concurrent_control of the loop for the threads, 0: none
  subroutine find_shared_loop(first, control)
    integer, intent(in) :: first
    integer, intent(out) :: control
    integer :: header, n, k
    control = 0
    owns = 0
    if (has_one_thread .or. shares_no_loops) return
    n = child_of_kind(first, r_loop_control)
    if (n == 0) return
    header = child_of_kind(n, r_concurrent_header)
    if (header == 0) return
    indices = 0
    changes = 0
    seen_count = 0
    work = 0
    weight = 1
    is_fit = .true.
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) then
        if (indices == index_limit) return
        indices = indices + 1
        index_of(indices) = node(node(n)%child)%symbol
        is_divided(indices) = .true.
      else if (node(n)%kind > 3000) then
        call read_values(n)
      end if
      n = node(n)%next
    end do
    loop_scope = symbol(index_of(1))%scope
    call look_at_list((node(first)%next))
    if (.not. is_fit) return
    k = 0
    n = node(header)%child
    do while (n > 0)                                 ! the last one, as neighbours in memory differ in the first subscript
      if (node(n)%kind == r_concurrent_control) then
        k = k + 1
        if (is_divided(k)) control = n
      end if
      n = node(n)%next
    end do
  end subroutine find_shared_loop

  recursive subroutine look_at_list(first)
    integer, intent(in) :: first
    integer :: n
    n = first
    do while (n > 0 .and. is_fit)
      call look_at(n)
      n = node(n)%next
    end do
  end subroutine look_at_list

  recursive subroutine look_at(n)
    integer, intent(in) :: n
    integer :: control, target
    integer(int64) :: before
    if (node(n)%kind > 3000) then
      call read_values(n)
      return
    end if
    if (node(n)%kind == 0) return
    if (has_label(n)) is_fit = .false.
    select case (node(n)%kind)
    case (r_assignment_stmt, r_where_assignment_stmt)
      target = node(n)%child
      if (node(n)%symbol > 0) is_fit = .false.       ! a procedure does it
      call read_values((node(target)%next))
      call change(target)
      work = work + weight
    case (r_call_stmt)
      call look_at_call((node(n)%child))
    case (r_do_construct)
      control = child_of_kind((node(n)%child), r_loop_control)
      if (control == 0) then
        is_fit = .false.
        return
      end if
      target = node(control)%child
      before = weight
      if (child_of_kind(control, r_concurrent_header) > 0) then
        if (child_of_kind(control, r_concurrent_locality) > 0) is_fit = .false.
        target = child_of_kind(control, r_concurrent_header)
        call read_header((node(target)%child))
      else if (node(target)%next == 0) then          ! do while
        call read_values(target)
      else
        call read_list((node(target)%next))
        call change(target)
      end if
      weight = min(10*weight, 100000_int64)
      call look_at_list((node(node(n)%child)%next))
      weight = before
    case (r_if_stmt, r_if_construct, r_if_then_stmt, r_else_if_stmt, r_else_stmt, r_end_if_stmt, r_case_construct, &
          r_select_case_stmt, r_case_stmt, r_end_select_stmt, r_case_selector, r_case_value_range, r_case_value, r_where_stmt, &
          r_where_construct, r_where_construct_stmt, r_where_body_construct, r_masked_elsewhere_stmt, r_elsewhere_stmt, &
          r_end_where_stmt, r_block, r_continue_stmt, r_cycle_stmt, r_end_do_stmt)
      call look_at_list((node(n)%child))
    case default
      is_fit = .false.
    end select
  end subroutine look_at

  function has_label(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: i
    i = statement_of(node(n)%token)
    answer = statement(i)%label /= 0 .and. statement(i)%first == node(n)%token
  end function has_label

  recursive subroutine read_header(first)            ! of a do concurrent within this one. Its indices are variables of their own
    integer, intent(in) :: first
    integer :: n
    n = first
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) then
        call read_list((node(node(n)%child)%next))
      else if (node(n)%kind > 3000) then
        call read_values(n)
      end if
      n = node(n)%next
    end do
  end subroutine read_header

  recursive subroutine read_list(first)              ! limits, which can stand in nodes of their own
    integer, intent(in) :: first
    integer :: n
    n = first
    do while (n > 0)
      if (node(n)%kind > 3000) call read_values(n)
      if (node(n)%kind > 0 .and. node(n)%kind < 3000) call read_list((node(n)%child))
      n = node(n)%next
    end do
  end subroutine read_list

  recursive subroutine read_values(n)
    integer, intent(in) :: n
    integer :: child, s
    if (n == 0) return
    if (node(n)%kind == e_images) is_fit = .false.
    work = work + weight
    if (node(n)%kind == e_call .or. node(n)%kind == e_intrinsic) work = work + 20*weight
    if (node(n)%kind == e_name .and. node(n)%symbol > 0) then
      s = node(n)%symbol
      if (symbol(s)%kind == s_variable .and. symbol(s)%rank == 0) then
        if (.not. is_listed(own, owns, s) .and. .not. is_listed(seen, seen_count, s)) then
          if (seen_count == own_limit) then
            is_fit = .false.
            return
          end if
          seen_count = seen_count + 1
          seen(seen_count) = s
        end if
      end if
    end if
    child = node(n)%child
    do while (child > 0 .and. is_fit)
      call read_values(child)
      child = node(child)%next
    end do
  end subroutine read_values

  function is_listed(list, count, s) result(answer)
    integer, intent(in) :: list(:)
    integer, intent(in) :: count, s
    logical :: answer
    integer :: i
    answer = .false.
    do i = 1, count
      if (list(i) == s) answer = .true.
    end do
  end function is_listed

  recursive subroutine look_at_call(n)               ! the procedure is pure
    integer, intent(in) :: n
    integer :: a, value, number, d, s
    is_fit = is_fit .and. node(n)%kind == e_call
    if (.not. is_fit) return
    s = node(n)%symbol
    if (s == 0) then
      is_fit = .false.
      return
    end if
    if (symbol(s)%arguments < 0 .or. symbol(s)%is_procedure .or. node(node(n)%child)%kind /= e_name) is_fit = .false.
    work = work + 20*weight
    number = 0
    a = node(node(n)%child)%next
    do while (a > 0 .and. is_fit)
      number = number + 1
      value = a
      d = 0
      if (node(a)%kind == e_alternate) is_fit = .false.
      if (node(a)%kind == e_named) then
        value = node(node(a)%child)%next
        number = dummy_number(s, token(node(a)%token)%value)
      end if
      if (is_fit .and. number > 0) d = dummy_at(s, number)
      if (d == 0) then
        is_fit = .false.
      else if (symbol(d)%intent == intent_in .or. symbol(d)%is_value .or. .not. is_place(value)) then
        call read_values(value)
      else
        call change(value)
      end if
      a = node(a)%next
    end do
  end subroutine look_at_call

  function is_place(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_name .or. node(n)%kind == e_element .or. node(n)%kind == e_part .or. node(n)%kind == e_member
  end function is_place

  recursive subroutine change(target)                ! a variable or a part of it
    integer, intent(in) :: target
    integer :: n, s, base, subscript, place, k, i, at
    integer(int64) :: offset
    logical :: has_parts
    integer :: found(index_limit)
    integer(int64) :: distance(index_limit)
    do k = 1, indices
      found(k) = 0
      distance(k) = 0
    end do
    n = target
    has_parts = .false.
    place = 0
    do while (node(n)%kind /= e_name)
      if (.not. is_place(n)) then
        is_fit = .false.
        return
      end if
      has_parts = .true.
      if (node(n)%kind == e_member) then
        s = node(n)%symbol
        if (s == 0) s = node(node(node(n)%child)%next)%symbol
        if (s == 0) then
          is_fit = .false.
          return
        end if
        if (symbol(s)%is_pointer) is_fit = .false.
      else
        subscript = node(node(n)%child)%next
        do while (subscript > 0)
          call read_values(subscript)
          place = place + 1
          call find_index(subscript, k, offset)
          if (k > 0) then
            found(k) = place
            distance(k) = offset
          end if
          subscript = node(subscript)%next
        end do
      end if
      n = node(n)%child
    end do
    s = node(n)%symbol
    if (s == 0) then
      is_fit = .false.
      return
    end if
    if (symbol(s)%kind /= s_variable) is_fit = .false.
    if (.not. is_fit .or. symbol(s)%scope == loop_scope) return
    if (symbol(s)%is_pointer .or. symbol(s)%is_associated .or. symbol(s)%is_volatile .or. symbol(s)%is_threadprivate .or. &
        symbol(s)%address > 0 .or. symbol(s)%corank > 0) then
      is_fit = .false.
      return
    end if
    if (.not. has_parts .and. symbol(s)%rank == 0) then
      call add_own(s)
      return
    end if
    base = 0
    do i = 1, changes
      if (changed(i) == s) base = i
    end do
    if (base == 0) then
      if (changes == array_limit) then
        is_fit = .false.
        return
      end if
      changes = changes + 1
      changed(changes) = s
      do k = 1, indices
        at = (changes - 1)*index_limit + k
        dimension_of(at) = found(k)
        offset_of(at) = distance(k)
        if (found(k) == 0) is_divided(k) = .false.
      end do
    else
      do k = 1, indices
        at = (base - 1)*index_limit + k
        if (dimension_of(at) /= found(k) .or. offset_of(at) /= distance(k)) is_divided(k) = .false.
      end do
    end if
  end subroutine change

  subroutine add_own(s)
    integer, intent(in) :: s
    integer :: base
    if (is_listed(own, owns, s)) return
    base = types(symbol(s)%type)%base
    ! s = s + x without reduce breaks the rules, but gives a sum in one thread
    if (is_listed(seen, seen_count, s) .or. owns == own_limit .or. symbol(s)%is_allocatable .or. symbol(s)%is_optional .or. &
        base /= b_integer .and. base /= b_real .and. base /= b_logical .or. types(symbol(s)%type)%kind > 8) then
      is_fit = .false.
      return
    end if
    owns = owns + 1
    own(owns) = s
  end subroutine add_own

  subroutine find_index(subscript, k, offset)        ! i, i + 1 or i - 1. k: 0 for everything else
    integer, intent(in) :: subscript
    integer, intent(out) :: k
    integer(int64), intent(out) :: offset
    integer :: n, other, i
    logical :: is_known, is_less
    k = 0
    offset = 0
    n = subscript
    if (node(n)%kind == e_binary) then
      is_less = is_symbol(node(n)%token, '-', ' ')
      if (.not. is_less .and. .not. is_symbol(node(n)%token, '+', ' ')) return
      other = node(node(n)%child)%next
      n = node(n)%child
      if (node(other)%kind /= e_literal) return
      call find_value(other, offset, is_known)
      if (.not. is_known) return
      if (is_less) offset = -offset
    end if
    if (node(n)%kind /= e_name) return
    do i = 1, indices
      if (index_of(i) == node(n)%symbol) k = i
    end do
  end subroutine find_index
end module loops_on_threads
