! New objects and their sizes: lengths and bounds from a declaration, first values of components.
module fortran_objects
  use, intrinsic :: iso_fortran_env, only: int64
  use messages, only: reject
  use tree, only: node
  use symbols, only: symbol, types, scope, entry, b_character, s_component, l_assumed
  use rule_numbers, only: r_explicit_shape_spec, r_lower_bound, r_assumed_implied_spec
  use ir, only: t_none, t_i32, t_i64, t_u64, o_constant, o_local, o_parameter, o_load, o_store, o_add, o_subtract, &
                o_multiply, o_less, o_call, o_return, o_if, o_copy_memory
  use ir_writer, only: add, add_plain, add_number, open_procedure, close_procedure, reserve_local, load_local, &
                       change_local, set_local, open_block, close_block, open_counted_loop, close_counted_loop
  use fortran_layout, only: bytes_of, needs_free, has_start, needs_start_code, has_simple_start, has_given_length, &
                            variable_bytes, dimension_place, is_text, d_address, d_length, d_lower, d_extent, d_stride, &
                            object, h_parameter
  use fortran_values, only: object_address, write_new_object, start_object, write_as, write_home, convert, prepared_count, &
                            forget, store_kind_of_box, open_address, load_box_field, add_offset, free_array, request_type, r_free, &
                            make_constant_box, store_start, write_box_count, n_allocate, n_element, &
                            statement_record, open_statement, close_statement, scale_length
  implicit none
  private
  public :: write_declared_length, store_declared_bounds, has_lower_bound, store_length, store_text_bytes, &
            write_bytes_of_box, renew_components, write_start_code

contains

  subroutine write_declared_length(s)                ! i32, not below 0
    integer, intent(in) :: s
    integer(int64) :: place
    if (object(s)%length >= 0) then
      call load_local(object(s)%length, t_i32)
    else if (symbol(s)%length > 0) then
      call open_address(place)
      call write_as(symbol(s)%length, t_i32)
      call scale_length(symbol(s)%type, t_i32)
      call add_plain(o_store, t_i32)
      call load_local(place, t_i32)
      call add_number(o_less, t_i32, 0_int64)
      call open_block(o_if)
      call set_local(place, t_i32, 0_int64)
      call close_block()
      call load_local(place, t_i32)
    else if (types(symbol(s)%type)%length >= 0) then
      call add(o_constant, t_i32, 0, bytes_of(symbol(s)%type))
    else if (object(s)%home == h_parameter) then
      call add(o_parameter, t_none, 0, object(s)%place - 1)
      call add_plain(o_load, t_i32)
    else if (types(symbol(s)%type)%length == l_assumed .and. symbol(s)%argument == 0) then
      call add(o_constant, t_i32, 0, 0_int64)        ! the result of another entry, which has no value here
    else
      call reject(symbol(s)%token, 'length not supported here')
    end if
  end subroutine write_declared_length

  ! Dimensions of a box from the declaration. The bytes of an element are stored already
  subroutine store_declared_bounds(s, box)
    integer, intent(in) :: s
    integer(int64), intent(in) :: box
    integer :: n, k, bound, before
    integer(int64) :: stride
    call store_kind_of_box(box, symbol(s)%rank, (symbol(s)%type))
    before = prepared_count
    stride = box + d_length
    n = 0
    if (symbol(s)%bounds > 0) then
      n = node(symbol(s)%bounds)%child
      if (node(symbol(s)%bounds)%kind == r_assumed_implied_spec) n = symbol(s)%bounds    ! a(*), a(0:*)
    end if
    do k = 1, symbol(s)%rank
      do while (n > 0)
        if (node(n)%kind /= 0) exit
        n = node(n)%next
      end do
      if (n == 0) call reject(symbol(s)%token, 'bounds not supported here')
      bound = node(n)%child
      call add(o_local, t_none, 0, box + dimension_place(k, d_lower))
      if (has_lower_bound(n)) then
        call write_as(node(bound)%child, t_i64)
        bound = node(bound)%next
      else
        call add(o_constant, t_i64, 0, 1_int64)
      end if
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, box + dimension_place(k, d_stride))
      call load_local(stride, t_i64)
      if (k > 1) then
        call load_local(box + dimension_place(k - 1, d_extent), t_i64)
        call add_plain(o_multiply, t_i64)
      end if
      call add_plain(o_store, t_i64)
      stride = box + dimension_place(k, d_stride)
      if (node(n)%kind == r_explicit_shape_spec) then
        call add(o_local, t_none, 0, box + dimension_place(k, d_extent))
        call write_as(node(bound)%child, t_i64)
        call load_local(box + dimension_place(k, d_lower), t_i64)
        call add_plain(o_subtract, t_i64)
        call add_number(o_add, t_i64, 1_int64)
        call add_plain(o_store, t_i64)
        call load_local(box + dimension_place(k, d_extent), t_i64)
        call add_number(o_less, t_i64, 0_int64)
        call open_block(o_if)
        call set_local(box + dimension_place(k, d_extent), t_i64, 0_int64)
        call close_block()
      else                                           ! *
        call set_local(box + dimension_place(k, d_extent), t_i64, -1_int64)
      end if
      n = node(n)%next
    end do
    call forget(before)
  end subroutine store_declared_bounds

  function has_lower_bound(n) result(answer)         ! in a dimension
    integer, intent(in) :: n
    logical :: answer
    integer :: bound
    answer = .false.
    bound = node(n)%child
    if (bound == 0) return
    if (node(n)%kind == r_explicit_shape_spec) then
      answer = node(bound)%next > 0
    else
      answer = node(bound)%kind == r_lower_bound
    end if
  end function has_lower_bound

  subroutine store_length(s)                         ! of a text, if it is not constant
    integer, intent(in) :: s
    integer(int64) :: place
    if (.not. is_text(s) .or. symbol(s)%length == 0) return
    if (object(s)%length >= 0) return
    call open_address(place)
    call write_declared_length(s)
    call add_plain(o_store, t_i32)
    object(s)%length = place
  end subroutine store_length

  subroutine store_text_bytes(d, box)                ! d_length for an argument or result
    integer, intent(in) :: d
    integer(int64), intent(in) :: box
    call add(o_local, t_none, 0, box + d_length)
    if (is_text(d) .and. types(symbol(d)%type)%length < 0) then
      call write_declared_length(d)
      call convert(t_i32, t_i64)
    else
      call add(o_constant, t_i64, 0, bytes_of(symbol(d)%type))
    end if
    call add_plain(o_store, t_i64)
  end subroutine store_text_bytes

  subroutine write_bytes_of_box(box, rank)           ! i64
    integer(int64), intent(in) :: box
    integer, intent(in) :: rank
    integer :: k
    call load_local(box + d_length, t_i64)
    do k = 1, rank
      call load_local(box + dimension_place(k, d_extent), t_i64)
      call add_plain(o_multiply, t_i64)
    end do
  end subroutine write_bytes_of_box

  subroutine renew_components(s)                     ! of a variable or each of its elements
    integer, intent(in) :: s
    integer(int64) :: address, count, box
    logical :: is_ended, is_spread
    integer :: name, k
    if (symbol(s)%argument > 0 .and. has_lengths_of_object(symbol(s)%type)) return           ! they stay
    is_ended = needs_free(symbol(s)%type) .and. symbol(s)%argument > 0
    call open_address(address)
    call write_home(s)
    if (object(s)%is_box) call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(count)
    if (object(s)%is_box) then
      call add(o_constant, t_i64, 0, 1_int64)
      do k = 1, symbol(s)%rank
        call write_home(s)
        call load_box_field(dimension_place(k, d_extent), t_i64)
        call add_plain(o_multiply, t_i64)
      end do
    else
      call add(o_constant, t_i64, 0, symbol(s)%elements)
    end if
    call add_plain(o_store, t_i64)
    if (is_ended .and. symbol(s)%rank > 0) then
      if (object(s)%is_box) then
        call open_address(box)
        call write_home(s)
        call add_plain(o_store, t_u64)
      else
        call make_constant_box(s, address, box)
      end if
      call free_array(box, symbol(s)%type)
      is_ended = .false.
    end if
    is_spread = .false.
    if (object(s)%is_box .and. symbol(s)%rank > 0) is_spread = symbol(s)%argument > 0
    call open_counted_loop(count)
    if (is_spread) then                              ! the elements can have gaps
      call add(o_local, t_none, 0, address)
      call load_local(count, t_i64)
      call add_number(o_subtract, t_i64, 1_int64)
      call write_home(s)
      call add(o_call, t_i64, n_element, 2_int64)
      call add_plain(o_store, t_i64)
    end if
    if (is_ended) then
      call request_type(r_free, symbol(s)%type, name)
      call load_local(address, t_u64)
      call add(o_call, t_none, name, 1_int64)
    end if
    if (has_start(symbol(s)%type)) call write_new_object(symbol(s)%type, address, symbol(s)%length)
    if (.not. is_spread) call change_local(address, t_u64, o_add, bytes_of(symbol(s)%type))
    call close_counted_loop(count)
  end subroutine renew_components

  function has_lengths_of_object(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    answer = symbol(types(type)%symbol)%result > 0
    if (answer) answer = needs_start_code(type)
  end function has_lengths_of_object

  ! ------ The procedure that gives an object the first values that are no data. Parameter: the address of the object,
  ! which has the values of its len parameters already

  subroutine write_start_code(type, name)
    integer, intent(in) :: type, name
    integer(int64) :: place
    integer :: e, s
    type(statement_record) :: statement
    call open_procedure(name)
    call open_address(object_address)
    call add(o_parameter, t_none, 0, 0_int64)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0)
      s = entry(e)%symbol
      e = entry(e)%next
      if (symbol(s)%kind /= s_component .or. symbol(s)%is_fixed) cycle
      call open_statement(statement)
      call open_address(place)
      call load_local(object_address, t_u64)
      call add_offset(symbol(s)%place)
      call add_plain(o_store, t_u64)
      if (symbol(s)%is_optional) call store_automatic_box(s, place)
      if (has_given_length(s) .and. .not. symbol(s)%is_optional) then
        call load_local(place, t_u64)                ! of an allocatable text
        call add_offset(int(d_length, int64))
        call write_as(symbol(s)%length, t_i64)
        call scale_length(symbol(s)%type, t_i64)
        call add_plain(o_store, t_i64)
      end if
      if (symbol(s)%start > 0) then
        if (.not. has_simple_start(s)) call store_start(s, place, symbol(s)%start)
      else if (.not. symbol(s)%is_pointer .and. .not. symbol(s)%is_procedure) then
        if (symbol(s)%is_optional .or. .not. symbol(s)%is_allocatable) call start_parts(s, place)
      end if
      call close_statement(statement)
    end do
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_start_code

  subroutine store_automatic_box(s, place)
    integer, intent(in) :: s
    integer(int64), intent(in) :: place
    integer(int64) :: box
    object(s)%length = -1
    call reserve_local(variable_bytes(s), 8, box)
    call store_text_bytes(s, box)
    call store_declared_bounds(s, box)
    call add(o_local, t_none, 0, box)
    call write_bytes_of_box(box, symbol(s)%rank)
    call add(o_call, t_i64, n_allocate, 1_int64)
    call add_plain(o_store, t_i64)
    call load_local(place, t_u64)
    call add(o_local, t_none, 0, box)
    call add(o_constant, t_u64, 0, variable_bytes(s))
    call add_plain(o_copy_memory, t_none)
  end subroutine store_automatic_box

  subroutine start_parts(s, place)                   ! each element of a component
    integer, intent(in) :: s
    integer(int64), intent(in) :: place
    integer(int64) :: address, count
    if (.not. has_start(symbol(s)%type)) return
    if (.not. symbol(s)%is_optional .and. .not. needs_start_code(symbol(s)%type)) return
    call open_address(address)
    call load_local(place, t_u64)
    if (symbol(s)%is_optional) call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(count)
    if (symbol(s)%is_optional) then
      call write_box_count(place, symbol(s)%rank)
    else
      call add(o_constant, t_i64, 0, symbol(s)%elements)
    end if
    call add_plain(o_store, t_i64)
    call open_counted_loop(count)
    if (symbol(s)%is_optional) call write_new_object(symbol(s)%type, address, symbol(s)%length)
    if (symbol(s)%parent > 0 .and. symbol(scope(symbol(s)%scope)%owner)%result > 0) then
      call start_object(symbol(s)%type, address, -1)
    else if (.not. symbol(s)%is_optional) then
      call start_object(symbol(s)%type, address, symbol(s)%length)
    end if
    call change_local(address, t_u64, o_add, bytes_of(symbol(s)%type))
    call close_counted_loop(count)
  end subroutine start_parts
end module fortran_objects
